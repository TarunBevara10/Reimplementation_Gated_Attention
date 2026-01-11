"""
Training script for Gated Attention models
Supports distributed training, mixed precision, and gradient accumulation
"""

import os
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
from torch.cuda.amp import autocast, GradScaler
import wandb
from tqdm import tqdm
import argparse
from pathlib import Path
import json
from typing import Optional

from gated_transformer import GatedTransformer
from data_utils import get_dataset, create_dataloaders


class Trainer:
    """Trainer class for Gated Attention models."""
    
    def __init__(
        self,
        model: GatedTransformer,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader],
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[torch.optim.lr_scheduler._LRScheduler],
        config: dict,
        device: torch.device,
        rank: int = 0,
        world_size: int = 1,
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.config = config
        self.device = device
        self.rank = rank
        self.world_size = world_size
        self.is_main = rank == 0
        
        # Training state
        self.global_step = 0
        self.epoch = 0
        self.best_val_loss = float('inf')
        
        # Mixed precision
        self.use_amp = config.get('use_amp', True)
        self.scaler = GradScaler() if self.use_amp else None
        
        # Gradient accumulation
        self.grad_accum_steps = config.get('gradient_accumulation_steps', 1)
        
        # Checkpointing
        self.checkpoint_dir = Path(config.get('checkpoint_dir', 'checkpoints'))
        self.checkpoint_dir.mkdir(exist_ok=True, parents=True)
        self.save_every = config.get('save_every', 1000)
        
        # Logging
        self.log_every = config.get('log_every', 10)
        if self.is_main and config.get('use_wandb', False):
            wandb.init(
                project=config.get('wandb_project', 'gated-attention'),
                config=config,
                name=config.get('run_name', None),
            )
        
        # Max grad norm for clipping
        self.max_grad_norm = config.get('max_grad_norm', 1.0)
    
    def train_epoch(self):
        """Train for one epoch."""
        self.model.train()
        total_loss = 0
        total_aux_loss = 0
        
        progress_bar = tqdm(
            self.train_loader,
            desc=f"Epoch {self.epoch}",
            disable=not self.is_main
        )
        
        for batch_idx, batch in enumerate(progress_bar):
            # Move batch to device
            input_ids = batch['input_ids'].to(self.device)
            labels = batch['labels'].to(self.device)
            attention_mask = batch.get('attention_mask', None)
            if attention_mask is not None:
                attention_mask = attention_mask.to(self.device)
            
            # Forward pass
            with autocast(enabled=self.use_amp):
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )
                loss = outputs['loss'] / self.grad_accum_steps
            
            # Backward pass
            if self.use_amp:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()
            
            # Accumulate losses
            total_loss += loss.item() * self.grad_accum_steps
            if outputs.get('aux_loss') is not None:
                total_aux_loss += outputs['aux_loss'].item()
            
            # Update weights
            if (batch_idx + 1) % self.grad_accum_steps == 0:
                if self.use_amp:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.max_grad_norm
                    )
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.max_grad_norm
                    )
                    self.optimizer.step()
                
                self.optimizer.zero_grad()
                
                if self.scheduler is not None:
                    self.scheduler.step()
                
                self.global_step += 1
                
                # Logging
                if self.global_step % self.log_every == 0 and self.is_main:
                    lr = self.optimizer.param_groups[0]['lr']
                    avg_loss = total_loss / (batch_idx + 1)
                    
                    log_dict = {
                        'train/loss': avg_loss,
                        'train/lr': lr,
                        'train/step': self.global_step,
                    }
                    
                    if self.model.use_moe:
                        avg_aux_loss = total_aux_loss / (batch_idx + 1)
                        log_dict['train/aux_loss'] = avg_aux_loss
                    
                    if wandb.run is not None:
                        wandb.log(log_dict, step=self.global_step)
                    
                    progress_bar.set_postfix({
                        'loss': f'{avg_loss:.4f}',
                        'lr': f'{lr:.2e}'
                    })
                
                # Save checkpoint
                if self.global_step % self.save_every == 0 and self.is_main:
                    self.save_checkpoint(f'step_{self.global_step}')
        
        return total_loss / len(self.train_loader)
    
    @torch.no_grad()
    def validate(self):
        """Validate the model."""
        if self.val_loader is None:
            return None
        
        self.model.eval()
        total_loss = 0
        
        for batch in tqdm(self.val_loader, desc="Validation",
                         disable=not self.is_main):
            input_ids = batch['input_ids'].to(self.device)
            labels = batch['labels'].to(self.device)
            attention_mask = batch.get('attention_mask', None)
            if attention_mask is not None:
                attention_mask = attention_mask.to(self.device)
            
            with autocast(enabled=self.use_amp):
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )
                loss = outputs['loss']
            
            total_loss += loss.item()
        
        avg_loss = total_loss / len(self.val_loader)
        
        if self.is_main:
            print(f"Validation loss: {avg_loss:.4f}")
            if wandb.run is not None:
                wandb.log({'val/loss': avg_loss}, step=self.global_step)
        
        return avg_loss
    
    def save_checkpoint(self, name: str):
        """Save model checkpoint."""
        checkpoint_path = self.checkpoint_dir / f'{name}.pt'
        
        # Get model state dict (unwrap DDP if needed)
        if isinstance(self.model, DDP):
            model_state = self.model.module.state_dict()
        else:
            model_state = self.model.state_dict()
        
        checkpoint = {
            'model': model_state,
            'optimizer': self.optimizer.state_dict(),
            'scheduler': self.scheduler.state_dict() if self.scheduler else None,
            'scaler': self.scaler.state_dict() if self.scaler else None,
            'global_step': self.global_step,
            'epoch': self.epoch,
            'config': self.config,
        }
        
        torch.save(checkpoint, checkpoint_path)
        print(f"Checkpoint saved: {checkpoint_path}")
    
    def load_checkpoint(self, checkpoint_path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        if isinstance(self.model, DDP):
            self.model.module.load_state_dict(checkpoint['model'])
        else:
            self.model.load_state_dict(checkpoint['model'])
        
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        
        if self.scheduler and checkpoint.get('scheduler'):
            self.scheduler.load_state_dict(checkpoint['scheduler'])
        
        if self.scaler and checkpoint.get('scaler'):
            self.scaler.load_state_dict(checkpoint['scaler'])
        
        self.global_step = checkpoint['global_step']
        self.epoch = checkpoint['epoch']
        
        print(f"Checkpoint loaded: {checkpoint_path}")
    
    def train(self, num_epochs: int):
        """Train for multiple epochs."""
        for epoch in range(self.epoch, num_epochs):
            self.epoch = epoch
            
            # Set epoch for distributed sampler
            if isinstance(self.train_loader.sampler, DistributedSampler):
                self.train_loader.sampler.set_epoch(epoch)
            
            # Train
            train_loss = self.train_epoch()
            
            if self.is_main:
                print(f"Epoch {epoch} - Train loss: {train_loss:.4f}")
            
            # Validate
            val_loss = self.validate()
            
            # Save best model
            if val_loss is not None and val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                if self.is_main:
                    self.save_checkpoint('best')
        
        if self.is_main:
            print("Training complete!")
            if wandb.run is not None:
                wandb.finish()


def setup_distributed():
    """Setup distributed training."""
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        rank = int(os.environ['RANK'])
        world_size = int(os.environ['WORLD_SIZE'])
        local_rank = int(os.environ['LOCAL_RANK'])
    else:
        rank = 0
        world_size = 1
        local_rank = 0
    
    if world_size > 1:
        dist.init_process_group(backend='nccl')
        torch.cuda.set_device(local_rank)
    
    return rank, world_size, local_rank


def main(args):
    """Main training function."""
    # Setup distributed
    rank, world_size, local_rank = setup_distributed()
    device = torch.device(f'cuda:{local_rank}' if torch.cuda.is_available() else 'cpu')
    
    # Load config
    with open(args.config, 'r') as f:
        config = json.load(f)
    
    # Override config with command line args
    if args.max_lr is not None:
        config['max_lr'] = args.max_lr
    if args.batch_size is not None:
        config['batch_size'] = args.batch_size
    
    # Create model
    model = GatedTransformer(**config['model'])
    model = model.to(device)
    
    if world_size > 1:
        model = DDP(model, device_ids=[local_rank])
    
    # Print model info
    if rank == 0:
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Total parameters: {total_params:,}")
        print(f"Trainable parameters: {trainable_params:,}")
    
    # Create dataloaders
    train_loader, val_loader = create_dataloaders(
        config['data'],
        config['batch_size'],
        world_size,
        rank,
    )
    
    # Create optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config['max_lr'],
        betas=(config.get('beta1', 0.9), config.get('beta2', 0.95)),
        weight_decay=config.get('weight_decay', 0.1),
    )
    
    # Create scheduler
    num_training_steps = len(train_loader) * config['num_epochs'] // config.get('gradient_accumulation_steps', 1)
    warmup_steps = config.get('warmup_steps', 1000)
    
    from transformers import get_cosine_schedule_with_warmup
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=num_training_steps,
    )
    
    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        config=config,
        device=device,
        rank=rank,
        world_size=world_size,
    )
    
    # Load checkpoint if specified
    if args.resume:
        trainer.load_checkpoint(args.resume)
    
    # Train
    trainer.train(config['num_epochs'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True,
                       help='Path to config JSON file')
    parser.add_argument('--resume', type=str, default=None,
                       help='Path to checkpoint to resume from')
    parser.add_argument('--max_lr', type=float, default=None,
                       help='Override max learning rate')
    parser.add_argument('--batch_size', type=int, default=None,
                       help='Override batch size')
    
    args = parser.parse_args()
    main(args)
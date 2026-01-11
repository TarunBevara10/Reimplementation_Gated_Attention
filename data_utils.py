"""
Data utilities for loading and preprocessing datasets
Supports multiple data formats and streaming
"""

import torch
from torch.utils.data import Dataset, DataLoader, DistributedSampler
from pathlib import Path
import json
import numpy as np
from typing import Dict, List, Optional, Tuple
from transformers import AutoTokenizer
import datasets


class TokenizedDataset(Dataset):
    """Dataset for pre-tokenized data."""
    
    def __init__(
        self,
        data_path: str,
        seq_len: int = 4096,
        tokenizer_name: str = "gpt2",
    ):
        self.seq_len = seq_len
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        
        # Load data
        data_path = Path(data_path)
        if data_path.is_dir():
            # Load from directory of jsonl files
            self.examples = []
            for file_path in sorted(data_path.glob("*.jsonl")):
                with open(file_path, 'r') as f:
                    for line in f:
                        self.examples.append(json.loads(line))
        else:
            # Load single file
            with open(data_path, 'r') as f:
                self.examples = [json.loads(line) for line in f]
    
    def __len__(self):
        return len(self.examples)
    
    def __getitem__(self, idx):
        example = self.examples[idx]
        
        # Get tokens (assuming pre-tokenized)
        if isinstance(example, dict):
            tokens = example.get('tokens', example.get('input_ids', []))
        else:
            tokens = example
        
        # Truncate or pad to seq_len
        if len(tokens) > self.seq_len:
            tokens = tokens[:self.seq_len]
        else:
            tokens = tokens + [self.tokenizer.pad_token_id] * (self.seq_len - len(tokens))
        
        input_ids = torch.tensor(tokens[:-1], dtype=torch.long)
        labels = torch.tensor(tokens[1:], dtype=torch.long)
        
        return {
            'input_ids': input_ids,
            'labels': labels,
        }


class StreamingDataset(Dataset):
    """Streaming dataset for large-scale training."""
    
    def __init__(
        self,
        data_paths: List[str],
        seq_len: int = 4096,
        tokenizer_name: str = "gpt2",
        shuffle: bool = True,
        seed: int = 42,
    ):
        self.seq_len = seq_len
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        self.shuffle = shuffle
        self.seed = seed
        
        # Load datasets
        self.datasets = []
        self.weights = []
        
        for path_or_config in data_paths:
            if isinstance(path_or_config, str):
                path = path_or_config
                weight = 1.0
            else:
                path = path_or_config['path']
                weight = path_or_config.get('weight', 1.0)
            
            ds = datasets.load_dataset(
                'json',
                data_files=path,
                split='train',
                streaming=True,
            )
            
            self.datasets.append(ds)
            self.weights.append(weight)
        
        # Normalize weights
        total_weight = sum(self.weights)
        self.weights = [w / total_weight for w in self.weights]
        
        # Create interleaved dataset
        self.dataset = datasets.interleave_datasets(
            self.datasets,
            probabilities=self.weights,
            seed=seed,
        )
        
        # Buffer for efficient batching
        self.buffer = []
        self.buffer_size = 10000
        self.iterator = iter(self.dataset)
    
    def _fill_buffer(self):
        """Fill buffer with examples."""
        while len(self.buffer) < self.buffer_size:
            try:
                example = next(self.iterator)
                
                # Tokenize text if not pre-tokenized
                if 'tokens' in example:
                    tokens = example['tokens']
                elif 'input_ids' in example:
                    tokens = example['input_ids']
                else:
                    text = example.get('text', '')
                    tokens = self.tokenizer.encode(text)
                
                self.buffer.extend(tokens)
            except StopIteration:
                break
    
    def __iter__(self):
        """Iterate over dataset."""
        while True:
            # Fill buffer if needed
            if len(self.buffer) < self.seq_len + 1:
                self._fill_buffer()
                if len(self.buffer) < self.seq_len + 1:
                    break
            
            # Extract sequence
            tokens = self.buffer[:self.seq_len + 1]
            self.buffer = self.buffer[self.seq_len + 1:]
            
            input_ids = torch.tensor(tokens[:-1], dtype=torch.long)
            labels = torch.tensor(tokens[1:], dtype=torch.long)
            
            yield {
                'input_ids': input_ids,
                'labels': labels,
            }


class MemMapDataset(Dataset):
    """Memory-mapped dataset for efficient large-scale training."""
    
    def __init__(
        self,
        data_path: str,
        seq_len: int = 4096,
        dtype: str = 'uint16',
    ):
        self.seq_len = seq_len
        self.dtype = np.dtype(dtype)
        
        # Load memory-mapped array
        data_path = Path(data_path)
        self.data = np.memmap(data_path, dtype=self.dtype, mode='r')
        
        # Calculate number of sequences
        self.num_sequences = len(self.data) // (seq_len + 1)
    
    def __len__(self):
        return self.num_sequences
    
    def __getitem__(self, idx):
        start_idx = idx * (self.seq_len + 1)
        end_idx = start_idx + self.seq_len + 1
        
        tokens = self.data[start_idx:end_idx].astype(np.int64)
        
        input_ids = torch.from_numpy(tokens[:-1])
        labels = torch.from_numpy(tokens[1:])
        
        return {
            'input_ids': input_ids,
            'labels': labels,
        }


def get_dataset(config: dict) -> Dataset:
    """Get dataset based on config."""
    dataset_type = config.get('type', 'tokenized')
    
    if dataset_type == 'tokenized':
        return TokenizedDataset(
            data_path=config['path'],
            seq_len=config.get('seq_len', 4096),
            tokenizer_name=config.get('tokenizer', 'gpt2'),
        )
    elif dataset_type == 'streaming':
        return StreamingDataset(
            data_paths=config['paths'],
            seq_len=config.get('seq_len', 4096),
            tokenizer_name=config.get('tokenizer', 'gpt2'),
            shuffle=config.get('shuffle', True),
            seed=config.get('seed', 42),
        )
    elif dataset_type == 'memmap':
        return MemMapDataset(
            data_path=config['path'],
            seq_len=config.get('seq_len', 4096),
            dtype=config.get('dtype', 'uint16'),
        )
    else:
        raise ValueError(f"Unknown dataset type: {dataset_type}")


def create_dataloaders(
    data_config: dict,
    batch_size: int,
    world_size: int = 1,
    rank: int = 0,
    num_workers: int = 4,
) -> Tuple[DataLoader, Optional[DataLoader]]:
    """Create train and validation dataloaders."""
    
    # Training dataset
    train_dataset = get_dataset(data_config['train'])
    
    # Validation dataset (optional)
    val_dataset = None
    if 'val' in data_config:
        val_dataset = get_dataset(data_config['val'])
    
    # Create samplers for distributed training
    train_sampler = None
    val_sampler = None
    
    if world_size > 1:
        train_sampler = DistributedSampler(
            train_dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
        )
        
        if val_dataset is not None:
            val_sampler = DistributedSampler(
                val_dataset,
                num_replicas=world_size,
                rank=rank,
                shuffle=False,
            )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=train_sampler,
        shuffle=(train_sampler is None),
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )
    
    val_loader = None
    if val_dataset is not None:
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            sampler=val_sampler,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
            drop_last=False,
        )
    
    return train_loader, val_loader


def prepare_data_for_training(
    input_files: List[str],
    output_path: str,
    tokenizer_name: str = "gpt2",
    seq_len: int = 4096,
):
    """
    Prepare raw text data for training.
    Tokenizes and saves as memory-mapped array.
    """
    from transformers import AutoTokenizer
    import numpy as np
    
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    
    all_tokens = []
    
    for input_file in input_files:
        print(f"Processing {input_file}...")
        
        with open(input_file, 'r') as f:
            for line in f:
                data = json.loads(line)
                text = data.get('text', '')
                
                if text:
                    tokens = tokenizer.encode(text)
                    all_tokens.extend(tokens)
                    all_tokens.append(tokenizer.eos_token_id)
    
    # Convert to numpy array
    tokens_array = np.array(all_tokens, dtype=np.uint16)
    
    # Save as memory-mapped file
    output_path = Path(output_path)
    output_path.parent.mkdir(exist_ok=True, parents=True)
    
    memmap = np.memmap(
        output_path,
        dtype=np.uint16,
        mode='w+',
        shape=tokens_array.shape
    )
    memmap[:] = tokens_array[:]
    memmap.flush()
    
    print(f"Saved {len(tokens_array):,} tokens to {output_path}")
    print(f"Number of sequences: {len(tokens_array) // seq_len:,}")


if __name__ == '__main__':
    # Example: Prepare data
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', nargs='+', required=True,
                       help='Input JSONL files')
    parser.add_argument('--output', type=str, required=True,
                       help='Output memmap file')
    parser.add_argument('--tokenizer', type=str, default='gpt2',
                       help='Tokenizer name')
    parser.add_argument('--seq_len', type=int, default=4096,
                       help='Sequence length')
    
    args = parser.parse_args()
    
    prepare_data_for_training(
        args.input,
        args.output,
        args.tokenizer,
        args.seq_len,
    )
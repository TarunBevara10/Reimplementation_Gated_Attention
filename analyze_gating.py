"""
Analysis tools for studying gating mechanisms
- Attention sink detection
- Gating score analysis
- Massive activation detection
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from tqdm import tqdm

from gated_transformer import GatedTransformer
from transformers import AutoTokenizer


class GatingAnalyzer:
    """Analyzer for gating mechanisms and attention patterns."""
    
    def __init__(
        self,
        model: GatedTransformer,
        tokenizer: AutoTokenizer,
        device: torch.device,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.model.eval()
    
    @torch.no_grad()
    def analyze_attention_sink(
        self,
        texts: List[str],
        max_length: int = 2048,
    ) -> Dict[str, np.ndarray]:
        """
        Analyze attention sink phenomenon.
        Returns proportion of attention to first token per layer.
        """
        first_token_attn = []
        
        for text in tqdm(texts, desc="Analyzing attention sink"):
            encoding = self.tokenizer(
                text,
                return_tensors='pt',
                truncation=True,
                max_length=max_length,
            )
            
            input_ids = encoding['input_ids'].to(self.device)
            
            # Forward with attention output
            outputs = self.model(
                input_ids=input_ids,
                output_attentions=True,
            )
            
            attentions = outputs['attentions']
            
            # Compute attention to first token
            layer_first_token = []
            
            for layer_attn in attentions:
                # layer_attn: [batch, n_heads, seq_len, seq_len]
                # Average over heads and batch
                avg_attn = layer_attn.mean(dim=(0, 1))  # [seq_len, seq_len]
                
                # Attention to first token (excluding first position)
                first_token_proportion = avg_attn[1:, 0].mean().item()
                layer_first_token.append(first_token_proportion)
            
            first_token_attn.append(layer_first_token)
        
        # Average over texts
        avg_first_token = np.mean(first_token_attn, axis=0)
        
        return {
            'layer_wise_first_token': avg_first_token,
            'overall_mean': avg_first_token.mean(),
            'per_sample': np.array(first_token_attn),
        }
    
    @torch.no_grad()
    def analyze_gating_scores(
        self,
        texts: List[str],
        max_length: int = 2048,
    ) -> Dict[str, np.ndarray]:
        """Analyze gating score distributions."""
        
        # Hook to capture gating scores
        gating_scores = {i: [] for i in range(self.model.n_layers)}
        
        def hook_fn(module, input, output, layer_idx):
            if hasattr(module.attention, 'gate') and module.attention.gate is not None:
                # Get hidden states from the output tuple
                # output is (hidden_states, ...)
                if isinstance(output, tuple):
                    hidden_states = output[0]
                else:
                    hidden_states = output
                
                # Compute gating scores
                gate_scores = module.attention.gate(hidden_states)
                
                if module.attention.gate_activation == 'sigmoid':
                    gate_scores = torch.sigmoid(gate_scores)
                elif module.attention.gate_activation == 'silu':
                    gate_scores = torch.nn.functional.silu(gate_scores)
                
                gating_scores[layer_idx].append(gate_scores.cpu().numpy())
        
        # Register hooks
        hooks = []
        for i, layer in enumerate(self.model.layers):
            hook = layer.register_forward_hook(
                lambda m, inp, out, idx=i: hook_fn(m, inp, out, idx)
            )
            hooks.append(hook)
        
        try:
            # Process texts
            for text in tqdm(texts, desc="Analyzing gating scores"):
                encoding = self.tokenizer(
                    text,
                    return_tensors='pt',
                    truncation=True,
                    max_length=max_length,
                )
                
                input_ids = encoding['input_ids'].to(self.device)
                _ = self.model(input_ids=input_ids)
        
        finally:
            # Remove hooks
            for hook in hooks:
                hook.remove()
        
        # Process collected scores
        results = {}
        
        for layer_idx in range(self.model.n_layers):
            if gating_scores[layer_idx]:
                layer_scores = np.concatenate(gating_scores[layer_idx], axis=0)
                
                results[f'layer_{layer_idx}'] = {
                    'mean': layer_scores.mean(),
                    'std': layer_scores.std(),
                    'min': layer_scores.min(),
                    'max': layer_scores.max(),
                    'histogram': np.histogram(layer_scores, bins=50, range=(0, 1))[0],
                }
        
        # Overall statistics
        all_scores = np.concatenate([
            np.concatenate(gating_scores[i], axis=0).flatten()
            for i in range(self.model.n_layers)
            if gating_scores[i]
        ])
        
        results['overall'] = {
            'mean': all_scores.mean(),
            'std': all_scores.std(),
            'min': all_scores.min(),
            'max': all_scores.max(),
            'sparsity_0.1': (all_scores < 0.1).mean(),
            'sparsity_0.5': (all_scores < 0.5).mean(),
        }
        
        return results
    
    @torch.no_grad()
    def analyze_massive_activations(
        self,
        texts: List[str],
        max_length: int = 2048,
    ) -> Dict[str, np.ndarray]:
        """Analyze massive activation phenomenon."""
        
        # Hook to capture hidden states
        hidden_states = {i: [] for i in range(self.model.n_layers)}
        
        def hook_fn(module, input, output, layer_idx):
            # output[0] is hidden states
            hidden_states[layer_idx].append(output[0].abs().max().item())
        
        # Register hooks
        hooks = []
        for i, layer in enumerate(self.model.layers):
            hook = layer.register_forward_hook(
                lambda m, inp, out, idx=i: hook_fn(m, inp, out, idx)
            )
            hooks.append(hook)
        
        try:
            # Process texts
            for text in tqdm(texts, desc="Analyzing activations"):
                encoding = self.tokenizer(
                    text,
                    return_tensors='pt',
                    truncation=True,
                    max_length=max_length,
                )
                
                input_ids = encoding['input_ids'].to(self.device)
                _ = self.model(input_ids=input_ids)
        
        finally:
            # Remove hooks
            for hook in hooks:
                hook.remove()
        
        # Process collected activations
        layer_max_activations = []
        
        for layer_idx in range(self.model.n_layers):
            if hidden_states[layer_idx]:
                max_act = max(hidden_states[layer_idx])
                layer_max_activations.append(max_act)
        
        return {
            'layer_wise_max': np.array(layer_max_activations),
            'overall_mean': np.mean(layer_max_activations),
            'overall_max': np.max(layer_max_activations),
        }
    
    def plot_attention_sink(
        self,
        results: Dict[str, np.ndarray],
        save_path: Optional[str] = None,
    ):
        """Plot attention sink analysis."""
        plt.figure(figsize=(12, 6))
        
        layer_wise = results['layer_wise_first_token']
        layers = np.arange(len(layer_wise))
        
        plt.bar(layers, layer_wise)
        plt.xlabel('Layer')
        plt.ylabel('Proportion of Attention to First Token')
        plt.title(f'Attention Sink Analysis (Mean: {results["overall_mean"]:.3f})')
        plt.axhline(y=results["overall_mean"], color='r', linestyle='--',
                   label=f'Mean: {results["overall_mean"]:.3f}')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    
    def plot_gating_scores(
        self,
        results: Dict,
        save_path: Optional[str] = None,
    ):
        """Plot gating score distributions."""
        fig, axes = plt.subplots(2, 1, figsize=(12, 10))
        
        # Layer-wise means
        layer_means = [
            results[f'layer_{i}']['mean']
            for i in range(self.model.n_layers)
            if f'layer_{i}' in results
        ]
        
        layers = np.arange(len(layer_means))
        axes[0].plot(layers, layer_means, marker='o')
        axes[0].set_xlabel('Layer')
        axes[0].set_ylabel('Mean Gating Score')
        axes[0].set_title('Layer-wise Mean Gating Scores')
        axes[0].grid(True, alpha=0.3)
        
        # Overall distribution
        overall = results['overall']
        info_text = (
            f"Mean: {overall['mean']:.3f}\n"
            f"Std: {overall['std']:.3f}\n"
            f"Sparsity (<0.1): {overall['sparsity_0.1']:.3f}\n"
            f"Sparsity (<0.5): {overall['sparsity_0.5']:.3f}"
        )
        
        axes[1].text(0.5, 0.5, info_text, transform=axes[1].transAxes,
                    fontsize=14, verticalalignment='center',
                    horizontalalignment='center',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        axes[1].set_title('Overall Gating Score Statistics')
        axes[1].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    
    def plot_massive_activations(
        self,
        results: Dict[str, np.ndarray],
        save_path: Optional[str] = None,
    ):
        """Plot massive activation analysis."""
        plt.figure(figsize=(12, 6))
        
        layer_wise = results['layer_wise_max']
        layers = np.arange(len(layer_wise))
        
        plt.plot(layers, layer_wise, marker='o')
        plt.xlabel('Layer')
        plt.ylabel('Maximum Activation Value')
        plt.title(f'Massive Activation Analysis (Max: {results["overall_max"]:.1f})')
        plt.axhline(y=results["overall_mean"], color='r', linestyle='--',
                   label=f'Mean: {results["overall_mean"]:.1f}')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()


def compare_models(
    model_paths: Dict[str, str],
    test_texts: List[str],
    output_dir: str,
):
    """Compare multiple models on gating analysis."""
    
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    results = {}
    
    for model_name, model_path in model_paths.items():
        print(f"\nAnalyzing {model_name}...")
        
        # Load model
        checkpoint = torch.load(model_path, map_location=device)
        config = checkpoint['config']
        
        model = GatedTransformer(**config['model'])
        model.load_state_dict(checkpoint['model'])
        model = model.to(device)
        
        # Load tokenizer
        tokenizer = AutoTokenizer.from_pretrained(
            config.get('tokenizer', 'gpt2')
        )
        
        # Create analyzer
        analyzer = GatingAnalyzer(model, tokenizer, device)
        
        # Run analyses
        attn_sink = analyzer.analyze_attention_sink(test_texts)
        massive_act = analyzer.analyze_massive_activations(test_texts)
        
        # Plot
        analyzer.plot_attention_sink(
            attn_sink,
            output_dir / f'{model_name}_attention_sink.png'
        )
        
        analyzer.plot_massive_activations(
            massive_act,
            output_dir / f'{model_name}_massive_activations.png'
        )
        
        # If model has gating, analyze scores
        if config['model'].get('gate_position') not in [None, 'none']:
            gating = analyzer.analyze_gating_scores(test_texts)
            analyzer.plot_gating_scores(
                gating,
                output_dir / f'{model_name}_gating_scores.png'
            )
            results[model_name] = {
                'attention_sink': attn_sink,
                'massive_activations': massive_act,
                'gating_scores': gating,
            }
        else:
            results[model_name] = {
                'attention_sink': attn_sink,
                'massive_activations': massive_act,
            }
    
    # Create comparison plots
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # Compare attention sink
    for model_name, result in results.items():
        axes[0].plot(
            result['attention_sink']['layer_wise_first_token'],
            label=f"{model_name} (mean: {result['attention_sink']['overall_mean']:.3f})"
        )
    
    axes[0].set_xlabel('Layer')
    axes[0].set_ylabel('Attention to First Token')
    axes[0].set_title('Attention Sink Comparison')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Compare massive activations
    for model_name, result in results.items():
        axes[1].plot(
            result['massive_activations']['layer_wise_max'],
            label=f"{model_name} (max: {result['massive_activations']['overall_max']:.1f})"
        )
    
    axes[1].set_xlabel('Layer')
    axes[1].set_ylabel('Maximum Activation')
    axes[1].set_title('Massive Activation Comparison')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\nComparison plots saved to {output_dir}")
    
    return results


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--models', nargs='+', required=True,
                       help='Model checkpoint paths (name:path format)')
    parser.add_argument('--test_data', type=str, required=True,
                       help='Test data file (JSONL with "text" field)')
    parser.add_argument('--output', type=str, default='analysis_results',
                       help='Output directory')
    parser.add_argument('--num_samples', type=int, default=100,
                       help='Number of test samples')
    
    args = parser.parse_args()
    
    # Parse model paths
    model_paths = {}
    for model_spec in args.models:
        name, path = model_spec.split(':')
        model_paths[name] = path
    
    # Load test texts
    import json
    test_texts = []
    with open(args.test_data, 'r') as f:
        for i, line in enumerate(f):
            if i >= args.num_samples:
                break
            data = json.loads(line)
            test_texts.append(data['text'])
    
    # Run comparison
    compare_models(model_paths, test_texts, args.output)
"""
Evaluation script for Gated Attention models
Supports multiple benchmarks: MMLU, HellaSwag, GSM8k, HumanEval, etc.
"""

import torch
import numpy as np
from tqdm import tqdm
import json
from pathlib import Path
from typing import Dict, List, Optional
import argparse

from gated_transformer import GatedTransformer
from transformers import AutoTokenizer
import datasets


class Evaluator:
    """Evaluator for language model benchmarks."""
    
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
    def compute_perplexity(
        self,
        dataset: datasets.Dataset,
        batch_size: int = 8,
        max_length: int = 4096,
    ) -> float:
        """Compute perplexity on a dataset."""
        total_loss = 0
        total_tokens = 0
        
        for i in tqdm(range(0, len(dataset), batch_size), desc="Computing PPL"):
            batch = dataset[i:min(i + batch_size, len(dataset))]
            
            # Tokenize
            if isinstance(batch['text'], str):
                texts = [batch['text']]
            else:
                texts = batch['text']
            
            encodings = self.tokenizer(
                texts,
                return_tensors='pt',
                padding=True,
                truncation=True,
                max_length=max_length,
            )
            
            input_ids = encodings['input_ids'].to(self.device)
            attention_mask = encodings['attention_mask'].to(self.device)
            
            # Forward pass
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=input_ids,
            )
            
            # Accumulate loss
            loss = outputs['loss']
            num_tokens = attention_mask.sum().item()
            
            total_loss += loss.item() * num_tokens
            total_tokens += num_tokens
        
        perplexity = np.exp(total_loss / total_tokens)
        return perplexity
    
    @torch.no_grad()
    def evaluate_multiple_choice(
        self,
        dataset: datasets.Dataset,
        context_key: str = 'context',
        choices_key: str = 'choices',
        label_key: str = 'label',
        batch_size: int = 1,
    ) -> Dict[str, float]:
        """Evaluate on multiple choice tasks (e.g., MMLU, HellaSwag)."""
        correct = 0
        total = 0
        
        for example in tqdm(dataset, desc="Evaluating"):
            context = example[context_key]
            choices = example[choices_key]
            label = example[label_key]
            
            # Compute likelihood for each choice
            likelihoods = []
            
            for choice in choices:
                text = f"{context} {choice}"
                
                # Tokenize
                encoding = self.tokenizer(
                    text,
                    return_tensors='pt',
                    truncation=True,
                    max_length=2048,
                )
                
                input_ids = encoding['input_ids'].to(self.device)
                
                # Get logits
                outputs = self.model(input_ids=input_ids)
                logits = outputs['logits']
                
                # Compute log likelihood
                shift_logits = logits[..., :-1, :].contiguous()
                shift_labels = input_ids[..., 1:].contiguous()
                
                log_probs = torch.nn.functional.log_softmax(shift_logits, dim=-1)
                log_likelihood = log_probs.gather(
                    -1, shift_labels.unsqueeze(-1)
                ).squeeze(-1).sum().item()
                
                likelihoods.append(log_likelihood)
            
            # Predict choice with highest likelihood
            prediction = np.argmax(likelihoods)
            
            if prediction == label:
                correct += 1
            total += 1
        
        accuracy = correct / total if total > 0 else 0
        
        return {
            'accuracy': accuracy,
            'correct': correct,
            'total': total,
        }
    
    @torch.no_grad()
    def evaluate_gsm8k(
        self,
        dataset: datasets.Dataset,
        max_new_tokens: int = 512,
    ) -> Dict[str, float]:
        """Evaluate on GSM8k math reasoning."""
        correct = 0
        total = 0
        
        for example in tqdm(dataset, desc="Evaluating GSM8k"):
            question = example['question']
            answer = example['answer']
            
            # Extract numerical answer
            true_answer = self._extract_answer(answer)
            
            # Generate response
            prompt = f"Question: {question}\nAnswer: Let's solve this step by step.\n"
            
            encoding = self.tokenizer(prompt, return_tensors='pt')
            input_ids = encoding['input_ids'].to(self.device)
            
            # Generate
            outputs = self.model.generate(
                input_ids,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=1.0,
                top_p=1.0,
            )
            
            generated = self.tokenizer.decode(
                outputs[0][input_ids.shape[1]:],
                skip_special_tokens=True
            )
            
            # Extract predicted answer
            pred_answer = self._extract_answer(generated)
            
            if pred_answer is not None and abs(pred_answer - true_answer) < 1e-3:
                correct += 1
            total += 1
        
        return {
            'accuracy': correct / total if total > 0 else 0,
            'correct': correct,
            'total': total,
        }
    
    @staticmethod
    def _extract_answer(text: str) -> Optional[float]:
        """Extract numerical answer from text."""
        import re
        
        # Look for patterns like "####" followed by number (GSM8k format)
        match = re.search(r'####\s*([-+]?[\d,]+\.?\d*)', text)
        if match:
            try:
                return float(match.group(1).replace(',', ''))
            except:
                pass
        
        # Look for last number in text
        numbers = re.findall(r'[-+]?[\d,]+\.?\d*', text)
        if numbers:
            try:
                return float(numbers[-1].replace(',', ''))
            except:
                pass
        
        return None
    
    @torch.no_grad()
    def evaluate_humaneval(
        self,
        dataset: datasets.Dataset,
        max_new_tokens: int = 512,
        n_samples: int = 1,
    ) -> Dict[str, float]:
        """Evaluate on HumanEval code generation."""
        from human_eval.evaluation import evaluate_functional_correctness
        
        samples = []
        
        for example in tqdm(dataset, desc="Generating code"):
            prompt = example['prompt']
            task_id = example['task_id']
            
            for _ in range(n_samples):
                # Generate code
                encoding = self.tokenizer(prompt, return_tensors='pt')
                input_ids = encoding['input_ids'].to(self.device)
                
                outputs = self.model.generate(
                    input_ids,
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=0.8,
                    top_p=0.95,
                )
                
                generated = self.tokenizer.decode(
                    outputs[0][input_ids.shape[1]:],
                    skip_special_tokens=True
                )
                
                # Extract code
                completion = prompt + generated
                
                samples.append({
                    'task_id': task_id,
                    'completion': completion,
                })
        
        # Save samples
        output_file = 'humaneval_samples.jsonl'
        with open(output_file, 'w') as f:
            for sample in samples:
                f.write(json.dumps(sample) + '\n')
        
        # Evaluate
        results = evaluate_functional_correctness(output_file)
        
        return results


def load_benchmark_dataset(benchmark_name: str) -> datasets.Dataset:
    """Load benchmark dataset."""
    
    if benchmark_name == 'mmlu':
        dataset = datasets.load_dataset(
            'cais/mmlu',
            'all',
            split='test',
        )
    elif benchmark_name == 'hellaswag':
        dataset = datasets.load_dataset(
            'hellaswag',
            split='validation',
        )
    elif benchmark_name == 'gsm8k':
        dataset = datasets.load_dataset(
            'gsm8k',
            'main',
            split='test',
        )
    elif benchmark_name == 'humaneval':
        dataset = datasets.load_dataset(
            'openai_humaneval',
            split='test',
        )
    elif benchmark_name == 'c-eval':
        dataset = datasets.load_dataset(
            'ceval/ceval-exam',
            'all',
            split='val',
        )
    elif benchmark_name == 'cmmlu':
        dataset = datasets.load_dataset(
            'haonan-li/cmmlu',
            'all',
            split='test',
        )
    else:
        raise ValueError(f"Unknown benchmark: {benchmark_name}")
    
    return dataset


def evaluate_all_benchmarks(
    model_path: str,
    output_dir: str,
    benchmarks: List[str],
    device: str = 'cuda',
):
    """Evaluate model on all benchmarks."""
    
    # Load model
    print(f"Loading model from {model_path}...")
    checkpoint = torch.load(model_path, map_location=device)
    config = checkpoint['config']
    
    model = GatedTransformer(**config['model'])
    model.load_state_dict(checkpoint['model'])
    model = model.to(device)
    model.eval()
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        config.get('tokenizer', 'gpt2')
    )
    
    # Create evaluator
    evaluator = Evaluator(model, tokenizer, device)
    
    # Run evaluations
    results = {}
    
    for benchmark in benchmarks:
        print(f"\nEvaluating {benchmark}...")
        
        try:
            dataset = load_benchmark_dataset(benchmark)
            
            if benchmark == 'mmlu':
                result = evaluator.evaluate_multiple_choice(
                    dataset,
                    context_key='question',
                    choices_key='choices',
                    label_key='answer',
                )
            elif benchmark == 'hellaswag':
                result = evaluator.evaluate_multiple_choice(
                    dataset,
                    context_key='ctx',
                    choices_key='endings',
                    label_key='label',
                )
            elif benchmark == 'gsm8k':
                result = evaluator.evaluate_gsm8k(dataset)
            elif benchmark == 'humaneval':
                result = evaluator.evaluate_humaneval(dataset)
            elif benchmark in ['c-eval', 'cmmlu']:
                result = evaluator.evaluate_multiple_choice(
                    dataset,
                    context_key='question',
                    choices_key='choices',
                    label_key='answer',
                )
            
            results[benchmark] = result
            print(f"{benchmark}: {result}")
            
        except Exception as e:
            print(f"Error evaluating {benchmark}: {e}")
            results[benchmark] = {'error': str(e)}
    
    # Save results
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)
    
    with open(output_dir / 'results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nResults saved to {output_dir / 'results.json'}")
    
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, required=True,
                       help='Path to model checkpoint')
    parser.add_argument('--output', type=str, default='eval_results',
                       help='Output directory')
    parser.add_argument('--benchmarks', nargs='+',
                       default=['mmlu', 'hellaswag', 'gsm8k'],
                       help='Benchmarks to evaluate')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device to use')
    
    args = parser.parse_args()
    
    evaluate_all_benchmarks(
        args.model,
        args.output,
        args.benchmarks,
        args.device,
    )
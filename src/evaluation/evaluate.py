"""
Comprehensive evaluation script for ATAG-based X-ray report generation.
Evaluates model performance on test set with multiple metrics.
"""

import os
import sys
import argparse
import yaml
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
import json
from typing import Dict, List, Any, Tuple

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

from src.models.atag_model import create_atag_model
from src.data.dataset import create_data_loaders
from src.evaluation.metrics import MetricsComputer, compute_generation_metrics, compute_classification_metrics
from src.visualization.results_viz import create_results_visualizer
import pickle


class ModelEvaluator:
    """Comprehensive model evaluation toolkit."""
    
    def __init__(self, model_path: str, config: Dict, vocab: Dict[str, int], device: torch.device):
        self.config = config
        self.vocab = vocab
        self.device = device
        
        # Load model
        self.model = self._load_model(model_path)
        
        # Initialize metrics computer
        self.metrics_computer = MetricsComputer(config['atag']['abnormalities'])
        
        # Initialize visualizer
        self.visualizer = create_results_visualizer(config)
        
    def _load_model(self, model_path: str):
        """Load trained model."""
        print(f"Loading model from: {model_path}")
        
        model = create_atag_model(self.config, len(self.vocab), self.vocab)
        checkpoint = torch.load(model_path, map_location=self.device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model = model.to(self.device)
        model.eval()
        
        return model
    
    def evaluate_test_set(self, test_loader, save_results: bool = True, 
                         output_dir: str = "evaluation_results") -> Dict[str, Any]:
        """
        Evaluate model on test set.
        
        Args:
            test_loader: Test data loader
            save_results: Whether to save detailed results
            output_dir: Output directory for results
            
        Returns:
            Dictionary containing evaluation results
        """
        print("Starting comprehensive evaluation on test set...")
        
        # Initialize result collectors
        all_generated_reports = []
        all_reference_reports = []
        all_abnormality_predictions = {'visual': [], 'graph': []}
        all_abnormality_targets = []
        all_attribute_predictions = {'visual': [], 'graph': []}
        all_attribute_targets = []
        all_sample_ids = []
        
        # Evaluation loop
        with torch.no_grad():
            for batch_idx, batch in enumerate(tqdm(test_loader, desc="Evaluating")):
                # Move to device
                batch = self._move_batch_to_device(batch)
                
                # Generate reports
                generation_outputs = self.model.generate_report(
                    batch['images'],
                    batch['atag_data'],
                    max_length=self.config['decoder']['lstm']['max_seq_length']
                )
                
                # Collect results
                all_generated_reports.extend(generation_outputs['reports'])
                all_reference_reports.extend(batch['report_texts'])
                all_sample_ids.extend(batch['sample_ids'])
                
                # Collect predictions
                all_abnormality_predictions['visual'].append(
                    generation_outputs['abnormality_predictions']['visual'].cpu()
                )
                all_abnormality_predictions['graph'].append(
                    generation_outputs['abnormality_predictions']['graph'].cpu()
                )
                all_abnormality_targets.append(batch['abnormality_labels'].cpu())
                
                all_attribute_predictions['visual'].append(
                    generation_outputs['attribute_predictions']['visual'].cpu()
                )
                all_attribute_predictions['graph'].append(
                    generation_outputs['attribute_predictions']['graph'].cpu()
                )
                all_attribute_targets.append(batch['attribute_labels'].cpu())
        
        # Concatenate predictions
        visual_abnorm_preds = torch.cat(all_abnormality_predictions['visual'], dim=0).numpy()
        graph_abnorm_preds = torch.cat(all_abnormality_predictions['graph'], dim=0).numpy()
        abnorm_targets = torch.cat(all_abnormality_targets, dim=0).numpy()
        
        visual_attr_preds = torch.cat(all_attribute_predictions['visual'], dim=0).numpy()
        graph_attr_preds = torch.cat(all_attribute_predictions['graph'], dim=0).numpy()
        attr_targets = torch.cat(all_attribute_targets, dim=0).numpy()
        
        # Compute metrics
        print("Computing evaluation metrics...")
        
        # Generation metrics
        generation_metrics = compute_generation_metrics(all_generated_reports, all_reference_reports)
        
        # Classification metrics
        visual_abnorm_metrics = compute_classification_metrics(visual_abnorm_preds, abnorm_targets)
        graph_abnorm_metrics = compute_classification_metrics(graph_abnorm_preds, abnorm_targets)
        visual_attr_metrics = compute_classification_metrics(visual_attr_preds, attr_targets)
        graph_attr_metrics = compute_classification_metrics(graph_attr_preds, attr_targets)
        
        # Comprehensive metrics
        comprehensive_metrics = self.metrics_computer.compute_all_metrics(
            all_generated_reports, all_reference_reports,
            visual_abnorm_preds, abnorm_targets,
            visual_attr_preds, attr_targets
        )
        
        # Compile results
        results = {
            'generation_metrics': generation_metrics,
            'visual_abnormality_metrics': visual_abnorm_metrics,
            'graph_abnormality_metrics': graph_abnorm_metrics,
            'visual_attribute_metrics': visual_attr_metrics,
            'graph_attribute_metrics': graph_attr_metrics,
            'comprehensive_metrics': comprehensive_metrics,
            'sample_results': {
                'generated_reports': all_generated_reports,
                'reference_reports': all_reference_reports,
                'sample_ids': all_sample_ids,
                'visual_abnormality_predictions': visual_abnorm_preds,
                'graph_abnormality_predictions': graph_abnorm_preds,
                'abnormality_targets': abnorm_targets,
                'visual_attribute_predictions': visual_attr_preds,
                'graph_attribute_predictions': graph_attr_preds,
                'attribute_targets': attr_targets
            }
        }
        
        # Save results
        if save_results:
            self._save_evaluation_results(results, output_dir)
        
        return results
    
    def evaluate_sample_reports(self, test_loader, num_samples: int = 10) -> List[Dict[str, Any]]:
        """Generate and evaluate sample reports for qualitative analysis."""
        print(f"Generating {num_samples} sample reports for qualitative evaluation...")
        
        sample_results = []
        samples_collected = 0
        
        with torch.no_grad():
            for batch in test_loader:
                if samples_collected >= num_samples:
                    break
                
                # Move to device
                batch = self._move_batch_to_device(batch)
                
                # Generate reports
                generation_outputs = self.model.generate_report(
                    batch['images'],
                    batch['atag_data']
                )
                
                # Process samples
                batch_size = min(len(generation_outputs['reports']), num_samples - samples_collected)
                
                for i in range(batch_size):
                    # Compute individual metrics
                    gen_report = generation_outputs['reports'][i]
                    ref_report = batch['report_texts'][i]
                    
                    individual_metrics = compute_generation_metrics([gen_report], [ref_report])
                    
                    sample_result = {
                        'sample_id': batch['sample_ids'][i],
                        'generated_report': gen_report,
                        'reference_report': ref_report,
                        'metrics': individual_metrics,
                        'abnormality_predictions': {
                            'visual': generation_outputs['abnormality_predictions']['visual'][i].cpu().numpy(),
                            'graph': generation_outputs['abnormality_predictions']['graph'][i].cpu().numpy()
                        },
                        'abnormality_targets': batch['abnormality_labels'][i].cpu().numpy(),
                        'image_path': batch['image_paths'][i]
                    }
                    
                    sample_results.append(sample_result)
                    samples_collected += 1
        
        return sample_results
    
    def create_evaluation_report(self, results: Dict[str, Any], 
                               sample_results: List[Dict[str, Any]],
                               output_dir: str = "evaluation_results") -> str:
        """Create comprehensive evaluation report."""
        os.makedirs(output_dir, exist_ok=True)
        
        report_path = os.path.join(output_dir, "evaluation_report.txt")
        
        with open(report_path, 'w') as f:
            f.write("ATAG-based X-ray Report Generation - Evaluation Report\n")
            f.write("=" * 60 + "\n\n")
            
            # Model configuration
            f.write("Model Configuration:\n")
            f.write("-" * 20 + "\n")
            f.write(f"Visual Encoder: {self.config['visual_encoder']['backbone']}\n")
            f.write(f"Graph Encoder: {self.config['graph_encoder']['model_type']}\n")
            f.write(f"Decoder: {self.config['decoder']['type']}\n")
            f.write(f"Vocabulary Size: {len(self.vocab)}\n\n")
            
            # Generation metrics
            f.write("Generation Metrics:\n")
            f.write("-" * 20 + "\n")
            gen_metrics = results['generation_metrics']
            f.write(f"BLEU-1: {gen_metrics['bleu1']:.4f}\n")
            f.write(f"BLEU-4: {gen_metrics['bleu4']:.4f}\n")
            f.write(f"ROUGE-L: {gen_metrics['rouge_l']:.4f}\n")
            f.write(f"CIDEr: {gen_metrics['cider']:.4f}\n")
            f.write(f"METEOR: {gen_metrics['meteor']:.4f}\n\n")
            
            # Classification metrics
            f.write("Classification Metrics:\n")
            f.write("-" * 20 + "\n")
            
            # Visual abnormality metrics
            visual_abnorm = results['visual_abnormality_metrics']
            f.write("Visual Abnormality Classification:\n")
            f.write(f"  Micro F1: {visual_abnorm['micro_f1']:.4f}\n")
            f.write(f"  Macro F1: {visual_abnorm['macro_f1']:.4f}\n")
            f.write(f"  Micro AUC: {visual_abnorm['micro_auc']:.4f}\n\n")
            
            # Graph abnormality metrics
            graph_abnorm = results['graph_abnormality_metrics']
            f.write("Graph Abnormality Classification:\n")
            f.write(f"  Micro F1: {graph_abnorm['micro_f1']:.4f}\n")
            f.write(f"  Macro F1: {graph_abnorm['macro_f1']:.4f}\n")
            f.write(f"  Micro AUC: {graph_abnorm['micro_auc']:.4f}\n\n")
            
            # Clinical metrics
            comp_metrics = results['comprehensive_metrics']
            f.write("Clinical Metrics:\n")
            f.write("-" * 20 + "\n")
            f.write(f"Clinical Precision: {comp_metrics['clinical_precision']:.4f}\n")
            f.write(f"Clinical Recall: {comp_metrics['clinical_recall']:.4f}\n")
            f.write(f"Clinical F1: {comp_metrics['clinical_f1']:.4f}\n\n")
            
            # Diversity metrics
            f.write("Diversity Metrics:\n")
            f.write("-" * 20 + "\n")
            f.write(f"Distinct-1: {comp_metrics['distinct_1']:.4f}\n")
            f.write(f"Distinct-2: {comp_metrics['distinct_2']:.4f}\n")
            f.write(f"Entropy: {comp_metrics['entropy']:.4f}\n\n")
            
            # Sample results
            f.write("Sample Report Examples:\n")
            f.write("-" * 30 + "\n\n")
            
            for i, sample in enumerate(sample_results[:5]):  # Show top 5 samples
                f.write(f"Sample {i+1} (ID: {sample['sample_id']}):\n")
                f.write(f"BLEU-4: {sample['metrics']['bleu4']:.4f}, ROUGE-L: {sample['metrics']['rouge_l']:.4f}\n\n")
                f.write(f"Reference: {sample['reference_report']}\n\n")
                f.write(f"Generated: {sample['generated_report']}\n\n")
                f.write("-" * 50 + "\n\n")
        
        print(f"Evaluation report saved to: {report_path}")
        return report_path
    
    def create_visualizations(self, results: Dict[str, Any], 
                            sample_results: List[Dict[str, Any]],
                            output_dir: str = "evaluation_results"):
        """Create evaluation visualizations."""
        os.makedirs(output_dir, exist_ok=True)
        
        print("Creating evaluation visualizations...")
        
        # Metrics comparison plot
        metrics_dict = {
            'Generation': results['generation_metrics'],
            'Visual Classification': results['visual_abnormality_metrics'],
            'Graph Classification': results['graph_abnormality_metrics'],
            'Clinical': results['comprehensive_metrics']
        }
        
        comparison_fig = self.visualizer.plot_metrics_comparison(
            {k: v for k, v in metrics_dict.items() if isinstance(v, dict)},
            title="Model Performance Metrics"
        )
        comparison_path = os.path.join(output_dir, "metrics_comparison.png")
        comparison_fig.savefig(comparison_path, dpi=300, bbox_inches='tight')
        
        # Abnormality predictions visualization
        sample_data = results['sample_results']
        pred_fig = self.visualizer.plot_abnormality_predictions(
            sample_data['visual_abnormality_predictions'],
            sample_data['abnormality_targets'],
            self.config['atag']['abnormalities'],
            title="Abnormality Prediction Performance"
        )
        pred_path = os.path.join(output_dir, "abnormality_predictions.png")
        pred_fig.savefig(pred_path, dpi=300, bbox_inches='tight')
        
        # Word cloud of generated reports
        wordcloud_fig = self.visualizer.create_word_cloud(
            sample_data['generated_reports'],
            title="Generated Reports Word Cloud"
        )
        wordcloud_path = os.path.join(output_dir, "generated_reports_wordcloud.png")
        wordcloud_fig.savefig(wordcloud_path, dpi=300, bbox_inches='tight')
        
        print(f"Visualizations saved to: {output_dir}")
    
    def _move_batch_to_device(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """Move batch to device."""
        device_batch = {}
        for key, value in batch.items():
            if isinstance(value, torch.Tensor):
                device_batch[key] = value.to(self.device)
            elif hasattr(value, 'to'):
                device_batch[key] = value.to(self.device)
            else:
                device_batch[key] = value
        return device_batch
    
    def _save_evaluation_results(self, results: Dict[str, Any], output_dir: str):
        """Save evaluation results to files."""
        os.makedirs(output_dir, exist_ok=True)
        
        # Save metrics as JSON
        metrics_only = {
            'generation_metrics': results['generation_metrics'],
            'visual_abnormality_metrics': results['visual_abnormality_metrics'],
            'graph_abnormality_metrics': results['graph_abnormality_metrics'],
            'visual_attribute_metrics': results['visual_attribute_metrics'],
            'graph_attribute_metrics': results['graph_attribute_metrics'],
            'comprehensive_metrics': results['comprehensive_metrics']
        }
        
        metrics_path = os.path.join(output_dir, "evaluation_metrics.json")
        with open(metrics_path, 'w') as f:
            json.dump(metrics_only, f, indent=2)
        
        # Save sample results as CSV
        sample_data = results['sample_results']
        df_data = {
            'sample_id': sample_data['sample_ids'],
            'generated_report': sample_data['generated_reports'],
            'reference_report': sample_data['reference_reports']
        }
        
        df = pd.DataFrame(df_data)
        csv_path = os.path.join(output_dir, "sample_results.csv")
        df.to_csv(csv_path, index=False)
        
        print(f"Evaluation results saved to: {output_dir}")


def main():
    """Main evaluation function."""
    parser = argparse.ArgumentParser(description='Evaluate ATAG model on test set')
    parser.add_argument('--model_path', type=str, required=True,
                       help='Path to trained model checkpoint')
    parser.add_argument('--config_path', type=str, default='configs/model_config.yaml',
                       help='Path to model configuration')
    parser.add_argument('--data_dir', type=str, default='data/chest-xrays-indiana-university',
                       help='Path to dataset directory')
    parser.add_argument('--vocab_path', type=str, default='data/vocab.pkl',
                       help='Path to vocabulary file')
    parser.add_argument('--output_dir', type=str, default='evaluation_results',
                       help='Output directory for results')
    parser.add_argument('--device', type=str, default='auto',
                       help='Device to use (cuda/cpu/auto)')
    parser.add_argument('--num_samples', type=int, default=10,
                       help='Number of sample reports to generate')
    
    args = parser.parse_args()
    
    # Load configuration
    with open(args.config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Load training config for data loading
    with open('configs/training_config.yaml', 'r') as f:
        training_config = yaml.safe_load(f)
    
    config.update(training_config)
    
    # Set device
    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    
    print(f"Using device: {device}")
    
    # Load vocabulary
    with open(args.vocab_path, 'rb') as f:
        vocab = pickle.load(f)
    
    print(f"Loaded vocabulary with {len(vocab)} words")
    
    # Create data loaders
    print("Creating data loaders...")
    _, _, test_loader = create_data_loaders(args.data_dir, config)
    
    print(f"Test set size: {len(test_loader.dataset)}")
    
    # Initialize evaluator
    evaluator = ModelEvaluator(args.model_path, config, vocab, device)
    
    # Run evaluation
    print("Starting evaluation...")
    results = evaluator.evaluate_test_set(test_loader, save_results=True, output_dir=args.output_dir)
    
    # Generate sample reports
    sample_results = evaluator.evaluate_sample_reports(test_loader, num_samples=args.num_samples)
    
    # Create evaluation report
    evaluator.create_evaluation_report(results, sample_results, output_dir=args.output_dir)
    
    # Create visualizations
    evaluator.create_visualizations(results, sample_results, output_dir=args.output_dir)
    
    # Print summary
    print("\n" + "="*60)
    print("EVALUATION SUMMARY")
    print("="*60)
    
    gen_metrics = results['generation_metrics']
    print(f"BLEU-4: {gen_metrics['bleu4']:.4f}")
    print(f"ROUGE-L: {gen_metrics['rouge_l']:.4f}")
    print(f"CIDEr: {gen_metrics['cider']:.4f}")
    
    visual_abnorm = results['visual_abnormality_metrics']
    print(f"Visual Abnormality F1: {visual_abnorm['macro_f1']:.4f}")
    
    clinical_metrics = results['comprehensive_metrics']
    print(f"Clinical F1: {clinical_metrics['clinical_f1']:.4f}")
    
    print(f"\nDetailed results saved to: {args.output_dir}")
    print("Evaluation completed successfully!")


if __name__ == "__main__":
    main()

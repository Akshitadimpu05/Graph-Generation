"""
Report generation script for ATAG-based X-ray report generation.
Loads trained model and generates reports for given X-ray images.
"""

import os
import sys
import argparse
import yaml
import torch
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from typing import Dict, List, Any, Optional

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.models.atag_model import create_atag_model
from src.data.atag_utils import ATAGConstructor
from src.data.preprocessing import ReportPreprocessor, ImagePreprocessor
from src.visualization.graph_viz import create_atag_visualizer
from src.visualization.results_viz import create_results_visualizer
import pickle


class ReportGenerator:
    """Main class for generating radiology reports from X-ray images."""
    
    def __init__(self, model_path: str, config_path: str, vocab_path: str, device: str = 'auto'):
        """
        Initialize report generator.
        
        Args:
            model_path: Path to trained model checkpoint
            config_path: Path to model configuration
            vocab_path: Path to vocabulary file
            device: Device to use for inference
        """
        # Set device
        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        print(f"Using device: {self.device}")
        
        # Load configuration
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Load vocabulary
        with open(vocab_path, 'rb') as f:
            self.vocab = pickle.load(f)
        
        self.vocab_size = len(self.vocab)
        self.idx_to_word = {idx: word for word, idx in self.vocab.items()}
        
        # Initialize processors
        self.atag_constructor = ATAGConstructor(self.config)
        self.report_preprocessor = ReportPreprocessor(self.config)
        self.image_preprocessor = ImagePreprocessor(self.config)
        
        # Initialize visualizers
        self.graph_visualizer = create_atag_visualizer(self.config)
        self.results_visualizer = create_results_visualizer(self.config)
        
        # Load model
        self.model = self._load_model(model_path)
        
        print("Report generator initialized successfully!")
    
    def _load_model(self, model_path: str):
        """Load trained model from checkpoint."""
        print(f"Loading model from: {model_path}")
        
        # Create model
        model = create_atag_model(self.config, self.vocab_size, self.vocab, with_pretraining=False)
        
        # Load checkpoint
        checkpoint = torch.load(model_path, map_location=self.device)
        model.load_state_dict(checkpoint['model_state_dict'])
        
        model = model.to(self.device)
        model.eval()
        
        print("Model loaded successfully!")
        return model
    
    def generate_report(self, image_path: str, 
                       max_length: Optional[int] = None,
                       visualize: bool = True,
                       save_visualizations: bool = False,
                       output_dir: str = "outputs") -> Dict[str, Any]:
        """
        Generate radiology report for given X-ray image.
        
        Args:
            image_path: Path to X-ray image
            max_length: Maximum report length
            visualize: Whether to create visualizations
            save_visualizations: Whether to save visualizations
            output_dir: Output directory for visualizations
            
        Returns:
            Dictionary containing generated report and analysis
        """
        print(f"Generating report for: {image_path}")
        
        # Load and preprocess image
        image = self._load_and_preprocess_image(image_path)
        
        # Create dummy report for ATAG construction (in practice, this could be from a preliminary analysis)
        dummy_report = "Chest X-ray examination."
        
        # Construct ATAG
        visual_features = torch.randn(self.config['visual_encoder']['feature_dim'])  # Placeholder
        atag_data = self.atag_constructor.construct_atag_from_report(dummy_report, visual_features)
        atag_data = atag_data.to(self.device)
        
        # Prepare image tensor
        image_tensor = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).float().to(self.device)
        
        # Generate report
        with torch.no_grad():
            generation_outputs = self.model.generate_report(
                image_tensor, 
                atag_data,
                max_length=max_length or self.config['decoder']['lstm']['max_seq_length']
            )
        
        # Extract results
        generated_report = generation_outputs['reports'][0]
        abnormality_predictions = {
            'visual': generation_outputs['abnormality_predictions']['visual'][0].cpu().numpy(),
            'graph': generation_outputs['abnormality_predictions']['graph'][0].cpu().numpy()
        }
        attribute_predictions = {
            'visual': generation_outputs['attribute_predictions']['visual'][0].cpu().numpy(),
            'graph': generation_outputs['attribute_predictions']['graph'][0].cpu().numpy()
        }
        
        # Create analysis
        analysis = self._analyze_predictions(abnormality_predictions, attribute_predictions)
        
        # Create visualizations
        visualizations = {}
        if visualize:
            visualizations = self._create_visualizations(
                image, atag_data, generation_outputs, 
                save_visualizations, output_dir, os.path.basename(image_path)
            )
        
        results = {
            'image_path': image_path,
            'generated_report': generated_report,
            'abnormality_predictions': abnormality_predictions,
            'attribute_predictions': attribute_predictions,
            'analysis': analysis,
            'visualizations': visualizations
        }
        
        return results
    
    def generate_batch_reports(self, image_paths: List[str],
                             output_file: str = "batch_results.txt",
                             **kwargs) -> List[Dict[str, Any]]:
        """Generate reports for multiple images."""
        results = []
        
        print(f"Generating reports for {len(image_paths)} images...")
        
        for i, image_path in enumerate(image_paths):
            print(f"Processing {i+1}/{len(image_paths)}: {image_path}")
            
            try:
                result = self.generate_report(image_path, **kwargs)
                results.append(result)
            except Exception as e:
                print(f"Error processing {image_path}: {e}")
                results.append({
                    'image_path': image_path,
                    'error': str(e)
                })
        
        # Save results to file
        self._save_batch_results(results, output_file)
        
        return results
    
    def _load_and_preprocess_image(self, image_path: str) -> np.ndarray:
        """Load and preprocess X-ray image."""
        # Load image
        image = Image.open(image_path).convert('RGB')
        
        # Preprocess
        processed_image = self.image_preprocessor.preprocess_image(image)
        
        return processed_image
    
    def _analyze_predictions(self, abnormality_preds: Dict[str, np.ndarray],
                           attribute_preds: Dict[str, np.ndarray]) -> Dict[str, Any]:
        """Analyze model predictions."""
        analysis = {
            'detected_abnormalities': [],
            'detected_attributes': [],
            'confidence_scores': {},
            'summary': ""
        }
        
        # Analyze abnormalities
        abnormalities = self.config['atag']['abnormalities']
        threshold = 0.5
        
        for modality in ['visual', 'graph']:
            preds = abnormality_preds[modality]
            detected = []
            
            for i, abnorm in enumerate(abnormalities):
                if preds[i] > threshold:
                    detected.append({
                        'name': abnorm,
                        'confidence': float(preds[i])
                    })
            
            analysis['detected_abnormalities'].append({
                'modality': modality,
                'abnormalities': detected
            })
        
        # Analyze attributes
        attribute_names = []
        for attr_type, values in self.config['atag']['attributes'].items():
            for value in values:
                attribute_names.append(f"{attr_type}_{value}")
        
        for modality in ['visual', 'graph']:
            preds = attribute_preds[modality]
            detected = []
            
            for i, attr in enumerate(attribute_names):
                if i < len(preds) and preds[i] > threshold:
                    detected.append({
                        'name': attr,
                        'confidence': float(preds[i])
                    })
            
            analysis['detected_attributes'].append({
                'modality': modality,
                'attributes': detected
            })
        
        # Create summary
        visual_abnorms = [a['name'] for a in analysis['detected_abnormalities'][0]['abnormalities']]
        if visual_abnorms:
            analysis['summary'] = f"Detected abnormalities: {', '.join(visual_abnorms)}"
        else:
            analysis['summary'] = "No significant abnormalities detected"
        
        return analysis
    
    def _create_visualizations(self, image: np.ndarray, atag_data, generation_outputs: Dict,
                             save: bool, output_dir: str, image_name: str) -> Dict[str, Any]:
        """Create visualizations for the generated report."""
        visualizations = {}
        
        if save:
            os.makedirs(output_dir, exist_ok=True)
            base_name = os.path.splitext(image_name)[0]
        
        # ATAG visualization
        try:
            atag_fig = self.graph_visualizer.visualize_atag_static(
                atag_data, 
                title=f"ATAG for {image_name}"
            )
            visualizations['atag'] = atag_fig
            
            if save:
                atag_path = os.path.join(output_dir, f"{base_name}_atag.png")
                atag_fig.savefig(atag_path, dpi=300, bbox_inches='tight')
                print(f"Saved ATAG visualization: {atag_path}")
        except Exception as e:
            print(f"Error creating ATAG visualization: {e}")
        
        # Visual attention visualization
        if 'visual_attention' in generation_outputs:
            try:
                attention_maps = generation_outputs['visual_attention'][0].cpu().numpy()
                
                # Take attention from the last generation step
                if len(attention_maps.shape) > 2:
                    attention_map = attention_maps[-1]  # Last step
                else:
                    attention_map = attention_maps
                
                # Resize attention map to match image
                import cv2
                attention_resized = cv2.resize(attention_map, (image.shape[1], image.shape[0]))
                
                attention_fig = self.results_visualizer.plot_visual_attention_overlay(
                    image, attention_resized, 
                    title=f"Visual Attention for {image_name}"
                )
                visualizations['visual_attention'] = attention_fig
                
                if save:
                    attention_path = os.path.join(output_dir, f"{base_name}_attention.png")
                    attention_fig.savefig(attention_path, dpi=300, bbox_inches='tight')
                    print(f"Saved attention visualization: {attention_path}")
            except Exception as e:
                print(f"Error creating attention visualization: {e}")
        
        # Abnormality predictions visualization
        try:
            visual_preds = generation_outputs['abnormality_predictions']['visual'][0].cpu().numpy()
            graph_preds = generation_outputs['abnormality_predictions']['graph'][0].cpu().numpy()
            
            # Create comparison plot
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
            
            abnormalities = self.config['atag']['abnormalities']
            x_pos = np.arange(len(abnormalities))
            
            ax1.bar(x_pos, visual_preds, alpha=0.7, label='Visual Encoder')
            ax1.set_xlabel('Abnormalities')
            ax1.set_ylabel('Prediction Confidence')
            ax1.set_title('Visual Encoder Predictions')
            ax1.set_xticks(x_pos)
            ax1.set_xticklabels([a.replace('_', ' ').title() for a in abnormalities], rotation=45)
            ax1.axhline(y=0.5, color='r', linestyle='--', alpha=0.5, label='Threshold')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            
            ax2.bar(x_pos, graph_preds, alpha=0.7, color='orange', label='Graph Encoder')
            ax2.set_xlabel('Abnormalities')
            ax2.set_ylabel('Prediction Confidence')
            ax2.set_title('Graph Encoder Predictions')
            ax2.set_xticks(x_pos)
            ax2.set_xticklabels([a.replace('_', ' ').title() for a in abnormalities], rotation=45)
            ax2.axhline(y=0.5, color='r', linestyle='--', alpha=0.5, label='Threshold')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
            
            plt.tight_layout()
            visualizations['predictions'] = fig
            
            if save:
                pred_path = os.path.join(output_dir, f"{base_name}_predictions.png")
                fig.savefig(pred_path, dpi=300, bbox_inches='tight')
                print(f"Saved predictions visualization: {pred_path}")
        except Exception as e:
            print(f"Error creating predictions visualization: {e}")
        
        return visualizations
    
    def _save_batch_results(self, results: List[Dict[str, Any]], output_file: str):
        """Save batch results to file."""
        with open(output_file, 'w') as f:
            f.write("ATAG-based X-ray Report Generation Results\n")
            f.write("=" * 50 + "\n\n")
            
            for i, result in enumerate(results):
                f.write(f"Image {i+1}: {result['image_path']}\n")
                f.write("-" * 30 + "\n")
                
                if 'error' in result:
                    f.write(f"Error: {result['error']}\n\n")
                    continue
                
                f.write(f"Generated Report:\n{result['generated_report']}\n\n")
                f.write(f"Analysis Summary:\n{result['analysis']['summary']}\n\n")
                
                # Detected abnormalities
                visual_abnorms = result['analysis']['detected_abnormalities'][0]['abnormalities']
                if visual_abnorms:
                    f.write("Detected Abnormalities (Visual):\n")
                    for abnorm in visual_abnorms:
                        f.write(f"  - {abnorm['name']}: {abnorm['confidence']:.3f}\n")
                    f.write("\n")
                
                f.write("\n" + "="*50 + "\n\n")
        
        print(f"Batch results saved to: {output_file}")


def main():
    """Main function for report generation."""
    parser = argparse.ArgumentParser(description='Generate radiology reports from X-ray images')
    parser.add_argument('--model_path', type=str, required=True,
                       help='Path to trained model checkpoint')
    parser.add_argument('--config_path', type=str, default='configs/model_config.yaml',
                       help='Path to model configuration')
    parser.add_argument('--vocab_path', type=str, default='data/vocab.pkl',
                       help='Path to vocabulary file')
    parser.add_argument('--image_path', type=str, default=None,
                       help='Path to single X-ray image')
    parser.add_argument('--image_dir', type=str, default=None,
                       help='Directory containing X-ray images')
    parser.add_argument('--output_dir', type=str, default='outputs/generated_reports',
                       help='Output directory for results')
    parser.add_argument('--device', type=str, default='auto',
                       help='Device to use (cuda/cpu/auto)')
    parser.add_argument('--max_length', type=int, default=None,
                       help='Maximum report length')
    parser.add_argument('--no_visualize', action='store_true',
                       help='Disable visualizations')
    parser.add_argument('--save_visualizations', action='store_true',
                       help='Save visualizations to files')
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Initialize generator
    generator = ReportGenerator(
        model_path=args.model_path,
        config_path=args.config_path,
        vocab_path=args.vocab_path,
        device=args.device
    )
    
    # Generate reports
    if args.image_path:
        # Single image
        print(f"Generating report for single image: {args.image_path}")
        result = generator.generate_report(
            args.image_path,
            max_length=args.max_length,
            visualize=not args.no_visualize,
            save_visualizations=args.save_visualizations,
            output_dir=args.output_dir
        )
        
        # Print results
        print("\n" + "="*50)
        print("GENERATED REPORT:")
        print("="*50)
        print(result['generated_report'])
        print("\n" + "="*50)
        print("ANALYSIS:")
        print("="*50)
        print(result['analysis']['summary'])
        
        # Show detected abnormalities
        visual_abnorms = result['analysis']['detected_abnormalities'][0]['abnormalities']
        if visual_abnorms:
            print("\nDetected Abnormalities:")
            for abnorm in visual_abnorms:
                print(f"  - {abnorm['name'].replace('_', ' ').title()}: {abnorm['confidence']:.3f}")
    
    elif args.image_dir:
        # Multiple images
        image_extensions = ['.jpg', '.jpeg', '.png', '.dcm']
        image_paths = []
        
        for filename in os.listdir(args.image_dir):
            if any(filename.lower().endswith(ext) for ext in image_extensions):
                image_paths.append(os.path.join(args.image_dir, filename))
        
        if not image_paths:
            print(f"No images found in directory: {args.image_dir}")
            return
        
        print(f"Found {len(image_paths)} images in directory")
        
        results = generator.generate_batch_reports(
            image_paths,
            output_file=os.path.join(args.output_dir, "batch_results.txt"),
            max_length=args.max_length,
            visualize=not args.no_visualize,
            save_visualizations=args.save_visualizations,
            output_dir=args.output_dir
        )
        
        print(f"\nProcessed {len(results)} images")
        print(f"Results saved to: {args.output_dir}")
    
    else:
        print("Please provide either --image_path or --image_dir")
        return
    
    print("\nReport generation completed!")


if __name__ == "__main__":
    main()

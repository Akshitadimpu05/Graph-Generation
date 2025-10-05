"""
Phase 2 Training: Report Generation Decoder.
This phase trains the hierarchical LSTM decoder for generating radiology reports
while keeping the visual and graph encoders frozen.
"""

import os
import sys
import argparse
import yaml
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm
import wandb

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

from src.models.atag_model import create_atag_model
from src.data.dataset import create_data_loaders
from src.training.trainer import BaseTrainer, create_optimizer, create_scheduler, EarlyStopping
from src.evaluation.metrics import compute_generation_metrics


class Phase2Trainer(BaseTrainer):
    """Trainer for Phase 2: Report Generation Decoder training."""
    
    def __init__(self, model: nn.Module, config: Dict, device: torch.device, vocab: Dict[str, int]):
        super().__init__(model, config, device)
        
        self.vocab = vocab
        self.idx_to_word = {idx: word for word, idx in vocab.items()}
        
        # Phase 2 specific configuration
        self.phase2_config = config['training']['phase2']
        self.epochs = self.phase2_config['epochs']
        
        # Early stopping
        early_stopping_config = self.phase2_config['early_stopping']
        self.early_stopping = EarlyStopping(
            patience=early_stopping_config['patience'],
            min_delta=early_stopping_config['min_delta'],
            monitor=early_stopping_config['monitor'],
            mode='max'  # Maximizing BLEU score
        )
        
        # Freeze encoder parameters
        self._freeze_encoders()
        
    def _freeze_encoders(self):
        """Freeze visual and graph encoder parameters."""
        print("Freezing encoder parameters...")
        
        # Freeze visual encoder
        for param in self.model.visual_encoder.parameters():
            param.requires_grad = False
        
        # Freeze graph encoder
        for param in self.model.graph_encoder.parameters():
            param.requires_grad = False
        
        # Freeze feature fusion
        for param in self.model.feature_fusion.parameters():
            param.requires_grad = False
        
        # Count trainable parameters
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in self.model.parameters())
        
        print(f"Frozen encoders. Trainable parameters: {trainable_params:,} / {total_params:,}")
    
    def train(self, train_loader: DataLoader, val_loader: DataLoader):
        """Main training loop for Phase 2."""
        print("Starting Phase 2 Training: Report Generation Decoder")
        print(f"Training for {self.epochs} epochs")
        print(f"Device: {self.device}")
        print(f"Mixed Precision: {self.mixed_precision}")
        
        # Create optimizer and scheduler (only for decoder parameters)
        decoder_params = [p for p in self.model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(
            decoder_params,
            lr=self.phase2_config['learning_rate'],
            weight_decay=self.phase2_config['weight_decay']
        )
        
        scheduler = create_scheduler(optimizer, self.config, phase="phase2")
        
        # Training loop
        best_val_bleu = 0.0
        
        for epoch in range(1, self.epochs + 1):
            print(f"\nEpoch {epoch}/{self.epochs}")
            print("-" * 50)
            
            # Training
            train_metrics = self.train_epoch(train_loader, optimizer, epoch, phase="decoder")
            
            # Validation with generation metrics
            val_metrics = self.validate_epoch_with_generation(val_loader, epoch)
            
            # Learning rate scheduling
            if scheduler is not None:
                if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    scheduler.step(val_metrics.get('val/bleu4', 0))
                else:
                    scheduler.step()
            
            # Combine metrics
            all_metrics = {**train_metrics, **val_metrics}
            
            # Log metrics
            self.log_metrics(all_metrics, epoch)
            
            # Print epoch summary
            self._print_epoch_summary(epoch, train_metrics, val_metrics)
            
            # Save checkpoint
            current_bleu = val_metrics.get('val/bleu4', 0)
            is_best = current_bleu > best_val_bleu
            if is_best:
                best_val_bleu = current_bleu
            
            if epoch % self.config['logging']['save_interval'] == 0 or is_best:
                self.save_checkpoint(epoch, optimizer, scheduler, all_metrics, is_best)
            
            # Early stopping check
            if self.early_stopping(val_metrics):
                print(f"\nEarly stopping triggered at epoch {epoch}")
                break
        
        print("\nPhase 2 Training completed!")
        print(f"Best validation BLEU-4: {best_val_bleu:.4f}")
        
        # Plot training curves
        self.plot_training_curves(save_path="outputs/phase2_training_curves.png")
    
    def validate_epoch_with_generation(self, val_loader: DataLoader, epoch: int) -> Dict[str, float]:
        """Validate with generation metrics computation."""
        self.model.eval()
        
        total_loss = 0.0
        num_batches = 0
        
        # Collect generated and reference reports
        generated_reports = []
        reference_reports = []
        
        with torch.no_grad():
            progress_bar = tqdm(val_loader, desc=f"Validation {epoch}")
            
            for batch in progress_bar:
                # Move batch to device
                batch = self._move_batch_to_device(batch)
                
                # Forward pass for loss computation
                outputs = self._forward_pass(batch, phase="decoder")
                losses = self._compute_losses(outputs, batch, phase="decoder")
                
                total_loss += losses['total_loss'].item()
                num_batches += 1
                
                # Generate reports for metrics
                generated_outputs = self.model.generate_report(
                    batch['images'], 
                    batch['atag_data'],
                    max_length=self.config['decoder']['lstm']['max_seq_length']
                )
                
                # Collect reports
                generated_reports.extend(generated_outputs['reports'])
                reference_reports.extend(batch['report_texts'])
                
                # Update progress bar
                progress_bar.set_postfix({
                    'val_loss': f"{losses['total_loss'].item():.4f}",
                    'avg_val_loss': f"{total_loss / num_batches:.4f}"
                })
        
        # Compute generation metrics
        generation_metrics = compute_generation_metrics(generated_reports, reference_reports)
        
        # Combine all metrics
        val_metrics = {
            'val/total_loss': total_loss / num_batches,
            'val/generation_loss': total_loss / num_batches,
            **{f"val/{k}": v for k, v in generation_metrics.items()}
        }
        
        return val_metrics
    
    def _print_epoch_summary(self, epoch: int, train_metrics: Dict, val_metrics: Dict):
        """Print epoch summary."""
        print(f"\nEpoch {epoch} Summary:")
        print(f"Train Loss: {train_metrics.get('train/total_loss', 0):.4f}")
        print(f"Val Loss: {val_metrics.get('val/total_loss', 0):.4f}")
        
        # Generation metrics
        if 'val/bleu1' in val_metrics:
            print(f"BLEU-1: {val_metrics['val/bleu1']:.4f}")
        if 'val/bleu4' in val_metrics:
            print(f"BLEU-4: {val_metrics['val/bleu4']:.4f}")
        if 'val/rouge_l' in val_metrics:
            print(f"ROUGE-L: {val_metrics['val/rouge_l']:.4f}")
        if 'val/cider' in val_metrics:
            print(f"CIDEr: {val_metrics['val/cider']:.4f}")
    
    def generate_sample_reports(self, val_loader: DataLoader, num_samples: int = 5):
        """Generate sample reports for qualitative evaluation."""
        self.model.eval()
        
        samples_generated = 0
        
        with torch.no_grad():
            for batch in val_loader:
                if samples_generated >= num_samples:
                    break
                
                # Move batch to device
                batch = self._move_batch_to_device(batch)
                
                # Generate reports
                generated_outputs = self.model.generate_report(
                    batch['images'][:num_samples - samples_generated], 
                    batch['atag_data'],
                    max_length=self.config['decoder']['lstm']['max_seq_length']
                )
                
                # Print samples
                batch_size = min(len(generated_outputs['reports']), num_samples - samples_generated)
                
                for i in range(batch_size):
                    print(f"\n--- Sample {samples_generated + i + 1} ---")
                    print(f"Reference: {batch['report_texts'][i]}")
                    print(f"Generated: {generated_outputs['reports'][i]}")
                    
                    # Print abnormality predictions
                    visual_abnorm = generated_outputs['abnormality_predictions']['visual'][i]
                    graph_abnorm = generated_outputs['abnormality_predictions']['graph'][i]
                    
                    print("Visual Abnormality Predictions:")
                    abnormalities = self.config['atag']['abnormalities']
                    for j, abnorm in enumerate(abnormalities):
                        if visual_abnorm[j] > 0.5:
                            print(f"  {abnorm}: {visual_abnorm[j]:.3f}")
                    
                    print("Graph Abnormality Predictions:")
                    for j, abnorm in enumerate(abnormalities):
                        if graph_abnorm[j] > 0.5:
                            print(f"  {abnorm}: {graph_abnorm[j]:.3f}")
                
                samples_generated += batch_size


def load_phase1_checkpoint(model: nn.Module, checkpoint_path: str, device: torch.device):
    """Load Phase 1 checkpoint to initialize encoders."""
    print(f"Loading Phase 1 checkpoint: {checkpoint_path}")
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Load only encoder parameters
    model_state_dict = model.state_dict()
    checkpoint_state_dict = checkpoint['model_state_dict']
    
    # Filter encoder parameters
    encoder_params = {}
    for key, value in checkpoint_state_dict.items():
        if key.startswith(('visual_encoder.', 'graph_encoder.', 'feature_fusion.')):
            encoder_params[key] = value
    
    # Update model state dict
    model_state_dict.update(encoder_params)
    model.load_state_dict(model_state_dict)
    
    print(f"Loaded {len(encoder_params)} encoder parameters from Phase 1 checkpoint")


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description='Phase 2 Training: Report Generation Decoder')
    parser.add_argument('--config', type=str, default='configs/training_config.yaml',
                       help='Path to training configuration file')
    parser.add_argument('--data_dir', type=str, default='data/chest-xrays-indiana-university',
                       help='Path to dataset directory')
    parser.add_argument('--phase1_checkpoint', type=str, required=True,
                       help='Path to Phase 1 checkpoint')
    parser.add_argument('--resume', type=str, default=None,
                       help='Path to Phase 2 checkpoint to resume from')
    parser.add_argument('--device', type=str, default='auto',
                       help='Device to use (cuda/cpu/auto)')
    parser.add_argument('--generate_samples', action='store_true',
                       help='Generate sample reports after training')
    
    args = parser.parse_args()
    
    # Load configuration
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Load model configuration
    with open('configs/model_config.yaml', 'r') as f:
        model_config = yaml.safe_load(f)
    
    # Merge configurations
    config.update(model_config)
    
    # Set device
    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    
    print(f"Using device: {device}")
    
    # Set random seeds for reproducibility
    torch.manual_seed(config['training']['seed'])
    np.random.seed(config['training']['seed'])
    if torch.cuda.is_available():
        torch.cuda.manual_seed(config['training']['seed'])
    
    # Create data loaders
    print("Creating data loaders...")
    train_loader, val_loader, test_loader = create_data_loaders(args.data_dir, config)
    
    # Get vocabulary size from dataset
    vocab_size = len(train_loader.dataset.vocab)
    vocab = train_loader.dataset.vocab
    
    print(f"Dataset loaded:")
    print(f"  Train samples: {len(train_loader.dataset)}")
    print(f"  Val samples: {len(val_loader.dataset)}")
    print(f"  Test samples: {len(test_loader.dataset)}")
    print(f"  Vocabulary size: {vocab_size}")
    
    # Create model
    print("Creating ATAG model...")
    model = create_atag_model(config, vocab_size, vocab, with_pretraining=False)
    model = model.to(device)
    
    # Load Phase 1 checkpoint
    load_phase1_checkpoint(model, args.phase1_checkpoint, device)
    
    # Print model info
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model created:")
    print(f"  Total parameters: {total_params:,}")
    print(f"  Trainable parameters (before freezing): {trainable_params:,}")
    
    # Create trainer
    trainer = Phase2Trainer(model, config, device, vocab)
    
    # Resume from checkpoint if specified
    start_epoch = 0
    if args.resume:
        print(f"Resuming from checkpoint: {args.resume}")
        start_epoch = trainer.load_checkpoint(args.resume)
    
    # Start training
    try:
        trainer.train(train_loader, val_loader)
    except KeyboardInterrupt:
        print("\nTraining interrupted by user")
    except Exception as e:
        print(f"\nTraining failed with error: {e}")
        raise
    finally:
        trainer.cleanup()
    
    # Generate sample reports if requested
    if args.generate_samples:
        print("\nGenerating sample reports...")
        trainer.generate_sample_reports(val_loader, num_samples=10)
    
    print("Phase 2 training completed successfully!")


if __name__ == "__main__":
    main()

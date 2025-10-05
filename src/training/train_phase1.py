"""
Phase 1 Training: Visual and Graph Encoders for abnormality/attribute classification.
This phase trains the visual encoder (DenseNet-121) and graph encoder (GAT) 
to predict abnormalities and attributes from images and ATAGs.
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
from src.evaluation.metrics import compute_classification_metrics


class Phase1Trainer(BaseTrainer):
    """Trainer for Phase 1: Visual and Graph Encoder training."""
    
    def __init__(self, model: nn.Module, config: Dict, device: torch.device):
        super().__init__(model, config, device)
        
        # Phase 1 specific configuration
        self.phase1_config = config['training']['phase1']
        self.epochs = self.phase1_config['epochs']
        
        # Early stopping
        early_stopping_config = self.phase1_config['early_stopping']
        self.early_stopping = EarlyStopping(
            patience=early_stopping_config['patience'],
            min_delta=early_stopping_config['min_delta'],
            monitor=early_stopping_config['monitor'],
            mode='min'
        )
        
    def train(self, train_loader: DataLoader, val_loader: DataLoader):
        """Main training loop for Phase 1."""
        print("Starting Phase 1 Training: Visual and Graph Encoders")
        print(f"Training for {self.epochs} epochs")
        print(f"Device: {self.device}")
        print(f"Mixed Precision: {self.mixed_precision}")
        
        # Create optimizer and scheduler
        optimizer = create_optimizer(self.model, self.config)
        scheduler = create_scheduler(optimizer, self.config, phase="phase1")
        
        # Training loop
        best_val_loss = float('inf')
        
        for epoch in range(1, self.epochs + 1):
            print(f"\nEpoch {epoch}/{self.epochs}")
            print("-" * 50)
            
            # Training
            train_metrics = self.train_epoch(train_loader, optimizer, epoch, phase="full")
            
            # Validation
            val_metrics = self.validate_epoch(val_loader, epoch, phase="full")
            
            # Learning rate scheduling
            if scheduler is not None:
                if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    scheduler.step(val_metrics['val/total_loss'])
                else:
                    scheduler.step()
            
            # Combine metrics
            all_metrics = {**train_metrics, **val_metrics}
            
            # Log metrics
            self.log_metrics(all_metrics, epoch)
            
            # Print epoch summary
            self._print_epoch_summary(epoch, train_metrics, val_metrics)
            
            # Save checkpoint
            is_best = val_metrics['val/total_loss'] < best_val_loss
            if is_best:
                best_val_loss = val_metrics['val/total_loss']
            
            if epoch % self.config['logging']['save_interval'] == 0 or is_best:
                self.save_checkpoint(epoch, optimizer, scheduler, all_metrics, is_best)
            
            # Early stopping check
            if self.early_stopping(val_metrics):
                print(f"\nEarly stopping triggered at epoch {epoch}")
                break
        
        print("\nPhase 1 Training completed!")
        print(f"Best validation loss: {best_val_loss:.4f}")
        
        # Plot training curves
        self.plot_training_curves(save_path="outputs/phase1_training_curves.png")
    
    def _print_epoch_summary(self, epoch: int, train_metrics: Dict, val_metrics: Dict):
        """Print epoch summary."""
        print(f"\nEpoch {epoch} Summary:")
        print(f"Train Loss: {train_metrics.get('train/total_loss', 0):.4f}")
        print(f"Val Loss: {val_metrics.get('val/total_loss', 0):.4f}")
        
        # Visual encoder metrics
        if 'train/visual_abnormality_loss' in train_metrics:
            print(f"Visual Abnormality Loss - Train: {train_metrics['train/visual_abnormality_loss']:.4f}, "
                  f"Val: {val_metrics.get('val/visual_abnormality_loss', 0):.4f}")
        
        if 'train/visual_attribute_loss' in train_metrics:
            print(f"Visual Attribute Loss - Train: {train_metrics['train/visual_attribute_loss']:.4f}, "
                  f"Val: {val_metrics.get('val/visual_attribute_loss', 0):.4f}")
        
        # Graph encoder metrics
        if 'train/graph_abnormality_loss' in train_metrics:
            print(f"Graph Abnormality Loss - Train: {train_metrics['train/graph_abnormality_loss']:.4f}, "
                  f"Val: {val_metrics.get('val/graph_abnormality_loss', 0):.4f}")
        
        if 'train/graph_attribute_loss' in train_metrics:
            print(f"Graph Attribute Loss - Train: {train_metrics['train/graph_attribute_loss']:.4f}, "
                  f"Val: {val_metrics.get('val/graph_attribute_loss', 0):.4f}")
        
        # Classification metrics
        if 'val/visual_abnormality_f1' in val_metrics:
            print(f"Visual Abnormality F1: {val_metrics['val/visual_abnormality_f1']:.4f}")
        
        if 'val/graph_abnormality_f1' in val_metrics:
            print(f"Graph Abnormality F1: {val_metrics['val/graph_abnormality_f1']:.4f}")


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description='Phase 1 Training: Visual and Graph Encoders')
    parser.add_argument('--config', type=str, default='configs/training_config.yaml',
                       help='Path to training configuration file')
    parser.add_argument('--data_dir', type=str, default='data/chest-xrays-indiana-university',
                       help='Path to dataset directory')
    parser.add_argument('--resume', type=str, default=None,
                       help='Path to checkpoint to resume from')
    parser.add_argument('--device', type=str, default='auto',
                       help='Device to use (cuda/cpu/auto)')
    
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
    
    # Print model info
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model created:")
    print(f"  Total parameters: {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")
    
    # Create trainer
    trainer = Phase1Trainer(model, config, device)
    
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
    
    print("Phase 1 training completed successfully!")


if __name__ == "__main__":
    main()

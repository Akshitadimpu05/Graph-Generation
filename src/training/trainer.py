"""
Training utilities and base trainer class for ATAG model.
Includes common training functions, logging, and checkpoint management.
"""

import os
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Dict, List, Tuple, Optional, Any
import numpy as np
from tqdm import tqdm
import wandb
from torch.cuda.amp import GradScaler, autocast
import yaml
from collections import defaultdict
import matplotlib.pyplot as plt

from ..models.atag_model import ATAGModel
from ..evaluation.metrics import compute_classification_metrics, compute_generation_metrics


class BaseTrainer:
    """Base trainer class with common training functionality."""
    
    def __init__(self, model: nn.Module, config: Dict, device: torch.device):
        self.model = model
        self.config = config
        self.device = device
        
        # Training configuration
        self.mixed_precision = config['training']['mixed_precision']
        self.gradient_clipping = config['training']['gradient_clipping']
        
        # Initialize scaler for mixed precision
        self.scaler = GradScaler() if self.mixed_precision else None
        
        # Logging
        self.use_wandb = config['logging']['use_wandb']
        self.log_interval = config['logging']['log_interval']
        
        # Checkpointing
        self.checkpoint_dir = "checkpoints"
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        
        # Metrics tracking
        self.train_metrics = defaultdict(list)
        self.val_metrics = defaultdict(list)
        
        # Initialize wandb if enabled
        if self.use_wandb:
            wandb.init(
                project=config['logging']['project_name'],
                config=config,
                name=f"atag_training_{int(time.time())}"
            )
    
    def train_epoch(self, train_loader: DataLoader, optimizer: torch.optim.Optimizer,
                   epoch: int, phase: str = "full") -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()
        
        total_loss = 0.0
        num_batches = 0
        epoch_metrics = defaultdict(float)
        
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch}")
        
        for batch_idx, batch in enumerate(progress_bar):
            # Move batch to device
            batch = self._move_batch_to_device(batch)
            
            # Forward pass
            if self.mixed_precision:
                with autocast():
                    outputs = self._forward_pass(batch, phase)
                    losses = self._compute_losses(outputs, batch, phase)
                    loss = losses['total_loss']
            else:
                outputs = self._forward_pass(batch, phase)
                losses = self._compute_losses(outputs, batch, phase)
                loss = losses['total_loss']
            
            # Backward pass
            optimizer.zero_grad()
            
            if self.mixed_precision:
                self.scaler.scale(loss).backward()
                
                # Gradient clipping
                if self.gradient_clipping > 0:
                    self.scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.gradient_clipping)
                
                self.scaler.step(optimizer)
                self.scaler.update()
            else:
                loss.backward()
                
                # Gradient clipping
                if self.gradient_clipping > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.gradient_clipping)
                
                optimizer.step()
            
            # Update metrics
            total_loss += loss.item()
            num_batches += 1
            
            for key, value in losses.items():
                if isinstance(value, torch.Tensor):
                    epoch_metrics[key] += value.item()
                else:
                    epoch_metrics[key] += value
            
            # Update progress bar
            progress_bar.set_postfix({
                'loss': f"{loss.item():.4f}",
                'avg_loss': f"{total_loss / num_batches:.4f}"
            })
            
            # Log to wandb
            if self.use_wandb and batch_idx % self.log_interval == 0:
                wandb.log({
                    'train/batch_loss': loss.item(),
                    'train/epoch': epoch,
                    'train/batch': batch_idx
                })
        
        # Average metrics over epoch
        avg_metrics = {}
        for key, value in epoch_metrics.items():
            avg_metrics[f"train/{key}"] = value / num_batches
        
        return avg_metrics
    
    def validate_epoch(self, val_loader: DataLoader, epoch: int, 
                      phase: str = "full") -> Dict[str, float]:
        """Validate for one epoch."""
        self.model.eval()
        
        total_loss = 0.0
        num_batches = 0
        epoch_metrics = defaultdict(float)
        
        # For computing classification metrics
        all_predictions = defaultdict(list)
        all_targets = defaultdict(list)
        
        with torch.no_grad():
            progress_bar = tqdm(val_loader, desc=f"Validation {epoch}")
            
            for batch in progress_bar:
                # Move batch to device
                batch = self._move_batch_to_device(batch)
                
                # Forward pass
                outputs = self._forward_pass(batch, phase)
                losses = self._compute_losses(outputs, batch, phase)
                
                # Update metrics
                total_loss += losses['total_loss'].item()
                num_batches += 1
                
                for key, value in losses.items():
                    if isinstance(value, torch.Tensor):
                        epoch_metrics[key] += value.item()
                    else:
                        epoch_metrics[key] += value
                
                # Collect predictions for metrics computation
                if phase in ["visual", "graph", "full"]:
                    # Visual predictions
                    if 'visual_abnormality_logits' in outputs:
                        all_predictions['visual_abnormality'].append(
                            torch.sigmoid(outputs['visual_abnormality_logits']).cpu()
                        )
                        all_targets['visual_abnormality'].append(
                            batch['abnormality_labels'].cpu()
                        )
                    
                    if 'visual_attribute_logits' in outputs:
                        all_predictions['visual_attribute'].append(
                            torch.sigmoid(outputs['visual_attribute_logits']).cpu()
                        )
                        all_targets['visual_attribute'].append(
                            batch['attribute_labels'].cpu()
                        )
                    
                    # Graph predictions
                    if 'graph_abnormality_logits' in outputs:
                        all_predictions['graph_abnormality'].append(
                            torch.sigmoid(outputs['graph_abnormality_logits']).cpu()
                        )
                        all_targets['graph_abnormality'].append(
                            batch['abnormality_labels'].cpu()
                        )
                    
                    if 'graph_attribute_logits' in outputs:
                        all_predictions['graph_attribute'].append(
                            torch.sigmoid(outputs['graph_attribute_logits']).cpu()
                        )
                        all_targets['graph_attribute'].append(
                            batch['attribute_labels'].cpu()
                        )
                
                # Update progress bar
                progress_bar.set_postfix({
                    'val_loss': f"{losses['total_loss'].item():.4f}",
                    'avg_val_loss': f"{total_loss / num_batches:.4f}"
                })
        
        # Compute classification metrics
        classification_metrics = self._compute_classification_metrics(
            all_predictions, all_targets
        )
        epoch_metrics.update(classification_metrics)
        
        # Average metrics over epoch
        avg_metrics = {}
        for key, value in epoch_metrics.items():
            avg_metrics[f"val/{key}"] = value / num_batches if not key.startswith('val/') else value
        
        return avg_metrics
    
    def _forward_pass(self, batch: Dict[str, Any], phase: str) -> Dict[str, torch.Tensor]:
        """Perform forward pass through model."""
        images = batch['images']
        atag_data = batch['atag_data']
        
        # Prepare target sequences for decoder training
        target_sequences = None
        if phase in ["decoder", "full"]:
            target_sequences = batch['report_tokens']
        
        outputs = self.model(images, atag_data, target_sequences, phase=phase)
        return outputs
    
    def _compute_losses(self, outputs: Dict[str, torch.Tensor], 
                       batch: Dict[str, Any], phase: str) -> Dict[str, torch.Tensor]:
        """Compute losses based on training phase."""
        targets = {
            'abnormalities': batch['abnormality_labels'],
            'attributes': batch['attribute_labels'],
            'reports': batch['report_tokens']
        }
        
        return self.model.compute_loss(outputs, targets, phase=phase)
    
    def _compute_classification_metrics(self, predictions: Dict[str, List], 
                                      targets: Dict[str, List]) -> Dict[str, float]:
        """Compute classification metrics."""
        metrics = {}
        
        for key in predictions:
            if predictions[key] and targets[key]:
                # Concatenate all predictions and targets
                pred_tensor = torch.cat(predictions[key], dim=0)
                target_tensor = torch.cat(targets[key], dim=0)
                
                # Compute metrics
                classification_metrics = compute_classification_metrics(
                    pred_tensor.numpy(), target_tensor.numpy()
                )
                
                # Add prefix to metric names
                for metric_name, value in classification_metrics.items():
                    metrics[f"{key}_{metric_name}"] = value
        
        return metrics
    
    def _move_batch_to_device(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """Move batch tensors to device."""
        device_batch = {}
        
        for key, value in batch.items():
            if isinstance(value, torch.Tensor):
                device_batch[key] = value.to(self.device)
            elif hasattr(value, 'to'):  # PyTorch Geometric Data
                device_batch[key] = value.to(self.device)
            else:
                device_batch[key] = value
        
        return device_batch
    
    def save_checkpoint(self, epoch: int, optimizer: torch.optim.Optimizer,
                       scheduler: Optional[torch.optim.lr_scheduler._LRScheduler],
                       metrics: Dict[str, float], is_best: bool = False):
        """Save model checkpoint."""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'metrics': metrics,
            'config': self.config
        }
        
        if scheduler is not None:
            checkpoint['scheduler_state_dict'] = scheduler.state_dict()
        
        # Save regular checkpoint
        checkpoint_path = os.path.join(self.checkpoint_dir, f"checkpoint_epoch_{epoch}.pth")
        torch.save(checkpoint, checkpoint_path)
        
        # Save best checkpoint
        if is_best:
            best_path = os.path.join(self.checkpoint_dir, "best_model.pth")
            torch.save(checkpoint, best_path)
            print(f"Saved best model at epoch {epoch}")
        
        print(f"Saved checkpoint: {checkpoint_path}")
    
    def load_checkpoint(self, checkpoint_path: str, optimizer: Optional[torch.optim.Optimizer] = None,
                       scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None) -> int:
        """Load model checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        
        if optimizer is not None and 'optimizer_state_dict' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        if scheduler is not None and 'scheduler_state_dict' in checkpoint:
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        epoch = checkpoint.get('epoch', 0)
        print(f"Loaded checkpoint from epoch {epoch}")
        
        return epoch
    
    def plot_training_curves(self, save_path: Optional[str] = None):
        """Plot training curves."""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Loss curves
        if 'train/total_loss' in self.train_metrics and 'val/total_loss' in self.val_metrics:
            axes[0, 0].plot(self.train_metrics['train/total_loss'], label='Train')
            axes[0, 0].plot(self.val_metrics['val/total_loss'], label='Validation')
            axes[0, 0].set_title('Total Loss')
            axes[0, 0].set_xlabel('Epoch')
            axes[0, 0].set_ylabel('Loss')
            axes[0, 0].legend()
            axes[0, 0].grid(True)
        
        # Classification metrics
        if 'val/visual_abnormality_f1' in self.val_metrics:
            axes[0, 1].plot(self.val_metrics['val/visual_abnormality_f1'], label='Visual F1')
            if 'val/graph_abnormality_f1' in self.val_metrics:
                axes[0, 1].plot(self.val_metrics['val/graph_abnormality_f1'], label='Graph F1')
            axes[0, 1].set_title('Abnormality F1 Score')
            axes[0, 1].set_xlabel('Epoch')
            axes[0, 1].set_ylabel('F1 Score')
            axes[0, 1].legend()
            axes[0, 1].grid(True)
        
        # Learning rate
        if hasattr(self, 'learning_rates'):
            axes[1, 0].plot(self.learning_rates)
            axes[1, 0].set_title('Learning Rate')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('LR')
            axes[1, 0].grid(True)
        
        # Generation metrics (if available)
        if 'val/bleu4' in self.val_metrics:
            axes[1, 1].plot(self.val_metrics['val/bleu4'], label='BLEU-4')
            if 'val/rouge_l' in self.val_metrics:
                axes[1, 1].plot(self.val_metrics['val/rouge_l'], label='ROUGE-L')
            axes[1, 1].set_title('Generation Metrics')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('Score')
            axes[1, 1].legend()
            axes[1, 1].grid(True)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def log_metrics(self, metrics: Dict[str, float], epoch: int):
        """Log metrics to wandb and internal tracking."""
        # Log to wandb
        if self.use_wandb:
            wandb.log({**metrics, 'epoch': epoch})
        
        # Store metrics internally
        for key, value in metrics.items():
            if key.startswith('train/'):
                self.train_metrics[key].append(value)
            elif key.startswith('val/'):
                self.val_metrics[key].append(value)
    
    def cleanup(self):
        """Cleanup resources."""
        if self.use_wandb:
            wandb.finish()


class EarlyStopping:
    """Early stopping utility."""
    
    def __init__(self, patience: int = 10, min_delta: float = 0.001, 
                 monitor: str = 'val_loss', mode: str = 'min'):
        self.patience = patience
        self.min_delta = min_delta
        self.monitor = monitor
        self.mode = mode
        
        self.best_score = None
        self.counter = 0
        self.early_stop = False
        
        self.mode_worse = np.greater if mode == 'min' else np.less
        self.mode_better = np.less if mode == 'min' else np.greater
    
    def __call__(self, metrics: Dict[str, float]) -> bool:
        """Check if training should stop early."""
        if self.monitor not in metrics:
            return False
        
        current_score = metrics[self.monitor]
        
        if self.best_score is None:
            self.best_score = current_score
        elif self.mode_better(current_score, self.best_score - self.min_delta):
            self.best_score = current_score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        
        return self.early_stop


def create_optimizer(model: nn.Module, config: Dict) -> torch.optim.Optimizer:
    """Create optimizer based on configuration."""
    optimizer_config = config['optimizer']
    
    if optimizer_config['type'].lower() == 'adamw':
        return torch.optim.AdamW(
            model.parameters(),
            lr=config['training']['phase1']['learning_rate'],
            weight_decay=config['training']['phase1']['weight_decay'],
            betas=optimizer_config['betas'],
            eps=optimizer_config['eps']
        )
    elif optimizer_config['type'].lower() == 'adam':
        return torch.optim.Adam(
            model.parameters(),
            lr=config['training']['phase1']['learning_rate'],
            weight_decay=config['training']['phase1']['weight_decay'],
            betas=optimizer_config['betas'],
            eps=optimizer_config['eps']
        )
    else:
        raise ValueError(f"Unknown optimizer type: {optimizer_config['type']}")


def create_scheduler(optimizer: torch.optim.Optimizer, config: Dict, 
                    phase: str = "phase1") -> Optional[torch.optim.lr_scheduler._LRScheduler]:
    """Create learning rate scheduler."""
    scheduler_config = config['training'][phase]['scheduler']
    
    if scheduler_config['type'].lower() == 'cosine':
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=config['training'][phase]['epochs'],
            eta_min=scheduler_config['min_lr']
        )
    elif scheduler_config['type'].lower() == 'step':
        return torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=scheduler_config['step_size'],
            gamma=scheduler_config['gamma']
        )
    elif scheduler_config['type'].lower() == 'cosine_warmup':
        return torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer,
            T_0=scheduler_config.get('warmup_epochs', 5),
            eta_min=scheduler_config['min_lr']
        )
    else:
        return None

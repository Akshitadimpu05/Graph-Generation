"""
Visual Encoder module using DenseNet-121 for extracting features from chest X-ray images.
Supports pretraining on ImageNet/CheXpert and fine-tuning for abnormality detection.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from typing import Dict, Tuple, Optional
import numpy as np


class DenseNetVisualEncoder(nn.Module):
    """
    DenseNet-121 based visual encoder for chest X-ray feature extraction.
    
    Features:
    - Pretrained on ImageNet with optional CheXpert fine-tuning
    - Multi-scale feature extraction
    - Abnormality classification heads
    - Spatial attention mechanisms
    """
    
    def __init__(self, config: Dict):
        super(DenseNetVisualEncoder, self).__init__()
        
        self.config = config
        self.feature_dim = config['visual_encoder']['feature_dim']
        self.dropout_rate = config['visual_encoder']['dropout']
        
        # Load pretrained DenseNet-121
        self.backbone = models.densenet121(pretrained=config['visual_encoder']['pretrained'])
        
        # Remove the final classifier
        self.backbone.classifier = nn.Identity()
        
        # Get the number of features from DenseNet-121
        densenet_features = self.backbone.features
        
        # Feature extraction layers
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.spatial_pool = nn.AdaptiveAvgPool2d((7, 7))  # For spatial features
        
        # Feature projection layers
        self.feature_projector = nn.Sequential(
            nn.Linear(1024, self.feature_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(self.dropout_rate),
            nn.Linear(self.feature_dim, self.feature_dim)
        )
        
        # Spatial attention mechanism
        self.spatial_attention = SpatialAttention(1024, 256)
        
        # Abnormality classification heads
        num_abnormalities = len(config['atag']['abnormalities'])
        self.abnormality_classifier = nn.Sequential(
            nn.Linear(self.feature_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(self.dropout_rate),
            nn.Linear(512, num_abnormalities)
        )
        
        # Attribute classification heads
        num_attributes = sum(len(attrs) for attrs in config['atag']['attributes'].values())
        self.attribute_classifier = nn.Sequential(
            nn.Linear(self.feature_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(self.dropout_rate),
            nn.Linear(512, num_attributes)
        )
        
        # Initialize weights
        self._initialize_weights()
        
        # Freeze backbone if specified
        if config['visual_encoder']['freeze_backbone']:
            self._freeze_backbone()
    
    def _initialize_weights(self):
        """Initialize weights for new layers."""
        for m in [self.feature_projector, self.abnormality_classifier, self.attribute_classifier]:
            for layer in m.modules():
                if isinstance(layer, nn.Linear):
                    nn.init.xavier_uniform_(layer.weight)
                    if layer.bias is not None:
                        nn.init.constant_(layer.bias, 0)
    
    def _freeze_backbone(self):
        """Freeze backbone parameters."""
        for param in self.backbone.parameters():
            param.requires_grad = False
    
    def forward(self, x: torch.Tensor, return_attention: bool = False) -> Dict[str, torch.Tensor]:
        """
        Forward pass through the visual encoder.
        
        Args:
            x: Input images [batch_size, 3, height, width]
            return_attention: Whether to return attention maps
            
        Returns:
            Dictionary containing:
            - features: Global image features [batch_size, feature_dim]
            - spatial_features: Spatial feature maps [batch_size, feature_dim, 7, 7]
            - abnormality_logits: Abnormality predictions [batch_size, num_abnormalities]
            - attribute_logits: Attribute predictions [batch_size, num_attributes]
            - attention_maps: Attention maps if return_attention=True
        """
        batch_size = x.size(0)
        
        # Extract features using DenseNet backbone
        features = self.backbone.features(x)  # [batch_size, 1024, H/32, W/32]
        
        # Apply spatial attention
        attended_features, attention_maps = self.spatial_attention(features)
        
        # Global pooling for classification
        global_features = self.global_pool(attended_features)  # [batch_size, 1024, 1, 1]
        global_features = global_features.view(batch_size, -1)  # [batch_size, 1024]
        
        # Spatial pooling for spatial features
        spatial_features = self.spatial_pool(attended_features)  # [batch_size, 1024, 7, 7]
        
        # Project features
        projected_features = self.feature_projector(global_features)  # [batch_size, feature_dim]
        
        # Classification heads
        abnormality_logits = self.abnormality_classifier(projected_features)
        attribute_logits = self.attribute_classifier(projected_features)
        
        # Prepare output dictionary
        output = {
            'features': projected_features,
            'spatial_features': spatial_features,
            'abnormality_logits': abnormality_logits,
            'attribute_logits': attribute_logits,
            'raw_features': global_features
        }
        
        if return_attention:
            output['attention_maps'] = attention_maps
        
        return output
    
    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract only the global features without classification."""
        with torch.no_grad():
            output = self.forward(x)
            return output['features']


class SpatialAttention(nn.Module):
    """Spatial attention mechanism for focusing on relevant image regions."""
    
    def __init__(self, in_channels: int, attention_dim: int):
        super(SpatialAttention, self).__init__()
        
        self.attention_conv = nn.Sequential(
            nn.Conv2d(in_channels, attention_dim, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(attention_dim, 1, kernel_size=1),
            nn.Sigmoid()
        )
        
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply spatial attention to input features.
        
        Args:
            x: Input feature maps [batch_size, channels, height, width]
            
        Returns:
            attended_features: Attention-weighted features
            attention_maps: Attention maps [batch_size, 1, height, width]
        """
        attention_maps = self.attention_conv(x)  # [batch_size, 1, height, width]
        attended_features = x * attention_maps  # Element-wise multiplication
        
        return attended_features, attention_maps


class MultiScaleVisualEncoder(nn.Module):
    """
    Multi-scale visual encoder that extracts features at different resolutions.
    Useful for capturing both fine-grained and coarse abnormality patterns.
    """
    
    def __init__(self, config: Dict):
        super(MultiScaleVisualEncoder, self).__init__()
        
        self.config = config
        self.scales = [224, 384, 512]  # Different input scales
        
        # Create encoders for different scales
        self.encoders = nn.ModuleList([
            DenseNetVisualEncoder(config) for _ in self.scales
        ])
        
        # Feature fusion layer
        total_feature_dim = len(self.scales) * config['visual_encoder']['feature_dim']
        self.fusion_layer = nn.Sequential(
            nn.Linear(total_feature_dim, config['visual_encoder']['feature_dim']),
            nn.ReLU(inplace=True),
            nn.Dropout(config['visual_encoder']['dropout'])
        )
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Forward pass through multi-scale encoder."""
        batch_size = x.size(0)
        scale_features = []
        
        for i, (encoder, scale) in enumerate(zip(self.encoders, self.scales)):
            # Resize input to different scales
            if x.size(-1) != scale:
                scaled_x = F.interpolate(x, size=(scale, scale), mode='bilinear', align_corners=False)
            else:
                scaled_x = x
            
            # Extract features at this scale
            output = encoder(scaled_x)
            scale_features.append(output['features'])
        
        # Fuse multi-scale features
        fused_features = torch.cat(scale_features, dim=1)
        final_features = self.fusion_layer(fused_features)
        
        # Use the first encoder for other outputs
        main_output = self.encoders[0](x)
        main_output['features'] = final_features
        
        return main_output


def create_visual_encoder(config: Dict, multi_scale: bool = False) -> nn.Module:
    """Factory function to create visual encoder."""
    if multi_scale:
        return MultiScaleVisualEncoder(config)
    else:
        return DenseNetVisualEncoder(config)


# Loss functions for visual encoder training
class VisualEncoderLoss(nn.Module):
    """Combined loss for visual encoder training."""
    
    def __init__(self, config: Dict):
        super(VisualEncoderLoss, self).__init__()
        
        self.config = config
        
        # Classification losses
        pos_weight = torch.tensor(config['loss']['classification']['pos_weight'])
        self.abnormality_loss = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        self.attribute_loss = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        
        # Loss weights
        self.abnorm_weight = config['loss']['weights']['abnormality_classification']
        self.attr_weight = config['loss']['weights']['attribute_classification']
    
    def forward(self, predictions: Dict[str, torch.Tensor], 
                targets: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Compute combined loss for visual encoder.
        
        Args:
            predictions: Model predictions
            targets: Ground truth targets
            
        Returns:
            Dictionary of losses
        """
        # Abnormality classification loss
        abnorm_loss = self.abnormality_loss(
            predictions['abnormality_logits'], 
            targets['abnormalities'].float()
        )
        
        # Attribute classification loss
        attr_loss = self.attribute_loss(
            predictions['attribute_logits'],
            targets['attributes'].float()
        )
        
        # Combined loss
        total_loss = (self.abnorm_weight * abnorm_loss + 
                     self.attr_weight * attr_loss)
        
        return {
            'total_loss': total_loss,
            'abnormality_loss': abnorm_loss,
            'attribute_loss': attr_loss
        }

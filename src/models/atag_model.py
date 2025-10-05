"""
Complete ATAG (Attributed Abnormality Graph) model for X-ray report generation.
Combines visual encoder, graph encoder, and hierarchical decoder.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional, Any
from torch_geometric.data import Data, Batch

from .visual_encoder import create_visual_encoder, VisualEncoderLoss
from .graph_encoder import create_graph_encoder, GraphEncoderLoss
from .decoder import create_decoder


class ATAGModel(nn.Module):
    """
    Complete ATAG model for radiology report generation.
    
    Architecture:
    1. Visual Encoder: DenseNet-121 → Visual features + Abnormality/Attribute predictions
    2. Graph Encoder: GAT → Graph embeddings + Abnormality/Attribute predictions  
    3. Decoder: Hierarchical LSTM → Report generation with attention
    """
    
    def __init__(self, config: Dict, vocab_size: int, vocab: Dict[str, int]):
        super(ATAGModel, self).__init__()
        
        self.config = config
        self.vocab_size = vocab_size
        self.vocab = vocab
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Create model components
        self.visual_encoder = create_visual_encoder(config)
        self.graph_encoder = create_graph_encoder(config, encoder_type="gat")
        self.decoder = create_decoder(config, vocab_size, decoder_type="hierarchical_lstm")
        
        # Feature fusion layers
        self.feature_fusion = FeatureFusion(
            visual_dim=config['visual_encoder']['feature_dim'],
            graph_dim=config['graph_encoder']['hidden_dim']
        )
        
        # Loss functions
        self.visual_loss_fn = VisualEncoderLoss(config)
        self.graph_loss_fn = GraphEncoderLoss(config)
        self.generation_loss_fn = nn.CrossEntropyLoss(
            ignore_index=vocab.get('<PAD>', 0),
            label_smoothing=config['loss']['generation'].get('label_smoothing', 0.0)
        )
        
        # Loss weights
        self.loss_weights = config['loss']['weights']
        
    def forward(self, images: torch.Tensor, atag_data: Data,
                target_sequences: Optional[torch.Tensor] = None,
                phase: str = "full") -> Dict[str, torch.Tensor]:
        """
        Forward pass through the complete ATAG model.
        
        Args:
            images: Input X-ray images [batch_size, 3, H, W]
            atag_data: ATAG data structure
            target_sequences: Target report sequences for training
            phase: Training phase ("visual", "graph", "decoder", "full")
            
        Returns:
            Dictionary containing model outputs and losses
        """
        outputs = {}
        
        # Visual encoding
        visual_outputs = self.visual_encoder(images, return_attention=True)
        outputs.update({f"visual_{k}": v for k, v in visual_outputs.items()})
        
        # Graph encoding
        if atag_data is not None and atag_data.x.size(0) > 0:
            graph_outputs = self.graph_encoder(atag_data, return_attention=True)
            outputs.update({f"graph_{k}": v for k, v in graph_outputs.items()})
        else:
            # Handle empty graphs
            batch_size = images.size(0)
            device = images.device
            graph_outputs = {
                'graph_embedding': torch.zeros(batch_size, self.config['graph_encoder']['hidden_dim'], device=device),
                'node_embeddings': torch.zeros(0, self.config['graph_encoder']['hidden_dim'], device=device),
                'abnormality_logits': torch.zeros(batch_size, len(self.config['atag']['abnormalities']), device=device),
                'attribute_logits': torch.zeros(batch_size, sum(len(attrs) for attrs in self.config['atag']['attributes'].values()), device=device)
            }
            outputs.update({f"graph_{k}": v for k, v in graph_outputs.items()})
        
        # Feature fusion
        fused_features = self.feature_fusion(
            visual_outputs['features'],
            graph_outputs['graph_embedding']
        )
        outputs['fused_features'] = fused_features
        
        # Report generation (only in decoder or full phase)
        if phase in ["decoder", "full"] and target_sequences is not None:
            # Prepare node features for attention (pad if necessary)
            batch_size = images.size(0)
            max_nodes = self.config['graph']['max_nodes']
            
            if graph_outputs['node_embeddings'].size(0) > 0:
                # Pad node features to max_nodes
                node_features = self._pad_node_features(
                    graph_outputs['node_embeddings'], 
                    batch_size, 
                    max_nodes
                )
            else:
                # Create dummy node features
                node_features = torch.zeros(
                    batch_size, max_nodes, self.config['graph_encoder']['hidden_dim'],
                    device=images.device
                )
            
            # Generate reports
            decoder_outputs = self.decoder(
                visual_features=visual_outputs['features'],
                graph_features=graph_outputs['graph_embedding'],
                spatial_features=visual_outputs['spatial_features'],
                node_features=node_features,
                target_sequences=target_sequences
            )
            outputs.update({f"decoder_{k}": v for k, v in decoder_outputs.items()})
        
        return outputs
    
    def generate_report(self, images: torch.Tensor, atag_data: Data,
                       max_length: Optional[int] = None,
                       beam_size: int = 1) -> Dict[str, Any]:
        """
        Generate radiology reports from images and ATAG data.
        
        Args:
            images: Input X-ray images
            atag_data: ATAG data structure
            max_length: Maximum generation length
            beam_size: Beam size for beam search
            
        Returns:
            Generated reports and attention visualizations
        """
        self.eval()
        
        with torch.no_grad():
            # Forward pass without target sequences
            outputs = self.forward(images, atag_data, target_sequences=None, phase="full")
            
            # Prepare inputs for generation
            batch_size = images.size(0)
            max_nodes = self.config['graph']['max_nodes']
            
            if outputs['graph_node_embeddings'].size(0) > 0:
                node_features = self._pad_node_features(
                    outputs['graph_node_embeddings'],
                    batch_size,
                    max_nodes
                )
            else:
                node_features = torch.zeros(
                    batch_size, max_nodes, self.config['graph_encoder']['hidden_dim'],
                    device=images.device
                )
            
            # Generate with decoder
            generation_outputs = self.decoder(
                visual_features=outputs['visual_features'],
                graph_features=outputs['graph_graph_embedding'],
                spatial_features=outputs['visual_spatial_features'],
                node_features=node_features,
                target_sequences=None,
                max_length=max_length or self.config['decoder']['lstm']['max_seq_length']
            )
            
            # Convert token IDs to text
            generated_reports = self._decode_sequences(
                generation_outputs['generated_sequences']
            )
            
            return {
                'reports': generated_reports,
                'visual_attention': generation_outputs.get('visual_attention'),
                'graph_attention': generation_outputs.get('graph_attention'),
                'abnormality_predictions': {
                    'visual': torch.sigmoid(outputs['visual_abnormality_logits']),
                    'graph': torch.sigmoid(outputs['graph_abnormality_logits'])
                },
                'attribute_predictions': {
                    'visual': torch.sigmoid(outputs['visual_attribute_logits']),
                    'graph': torch.sigmoid(outputs['graph_attribute_logits'])
                }
            }
    
    def compute_loss(self, outputs: Dict[str, torch.Tensor],
                    targets: Dict[str, torch.Tensor],
                    phase: str = "full") -> Dict[str, torch.Tensor]:
        """
        Compute multi-task loss for ATAG model.
        
        Args:
            outputs: Model outputs
            targets: Ground truth targets
            phase: Training phase
            
        Returns:
            Dictionary of losses
        """
        losses = {}
        total_loss = 0.0
        
        # Visual encoder losses
        if phase in ["visual", "full"]:
            visual_predictions = {
                'abnormality_logits': outputs['visual_abnormality_logits'],
                'attribute_logits': outputs['visual_attribute_logits']
            }
            visual_losses = self.visual_loss_fn(visual_predictions, targets)
            losses.update({f"visual_{k}": v for k, v in visual_losses.items()})
            total_loss += visual_losses['total_loss']
        
        # Graph encoder losses
        if phase in ["graph", "full"]:
            graph_predictions = {
                'abnormality_logits': outputs['graph_abnormality_logits'],
                'attribute_logits': outputs['graph_attribute_logits']
            }
            graph_losses = self.graph_loss_fn(graph_predictions, targets)
            losses.update({f"graph_{k}": v for k, v in graph_losses.items()})
            total_loss += graph_losses['total_loss']
        
        # Report generation loss
        if phase in ["decoder", "full"] and 'decoder_logits' in outputs:
            # Prepare targets for generation loss
            target_reports = targets['reports'][:, 1:]  # Remove <SOS> token
            decoder_logits = outputs['decoder_logits']
            
            # Flatten for cross-entropy loss
            gen_loss = self.generation_loss_fn(
                decoder_logits.reshape(-1, self.vocab_size),
                target_reports.reshape(-1)
            )
            
            losses['generation_loss'] = gen_loss
            total_loss += self.loss_weights['report_generation'] * gen_loss
        
        losses['total_loss'] = total_loss
        return losses
    
    def _pad_node_features(self, node_features: torch.Tensor, 
                          batch_size: int, max_nodes: int) -> torch.Tensor:
        """Pad node features to fixed size for batching."""
        if node_features.size(0) == 0:
            return torch.zeros(
                batch_size, max_nodes, node_features.size(-1),
                device=node_features.device
            )
        
        # Assume single graph for now - extend for batched graphs
        padded = torch.zeros(
            batch_size, max_nodes, node_features.size(-1),
            device=node_features.device
        )
        
        num_nodes = min(node_features.size(0), max_nodes)
        padded[0, :num_nodes] = node_features[:num_nodes]
        
        return padded
    
    def _decode_sequences(self, sequences: torch.Tensor) -> List[str]:
        """Convert token sequences to text reports."""
        # Create reverse vocabulary
        idx_to_word = {idx: word for word, idx in self.vocab.items()}
        
        reports = []
        for seq in sequences:
            words = []
            for token_id in seq:
                token_id = token_id.item()
                if token_id in idx_to_word:
                    word = idx_to_word[token_id]
                    if word == '<EOS>':
                        break
                    elif word not in ['<SOS>', '<PAD>']:
                        words.append(word)
            
            report = ' '.join(words)
            reports.append(report)
        
        return reports


class FeatureFusion(nn.Module):
    """Feature fusion module for combining visual and graph features."""
    
    def __init__(self, visual_dim: int, graph_dim: int):
        super(FeatureFusion, self).__init__()
        
        self.visual_projection = nn.Linear(visual_dim, visual_dim)
        self.graph_projection = nn.Linear(graph_dim, visual_dim)
        
        self.fusion_gate = nn.Sequential(
            nn.Linear(visual_dim * 2, visual_dim),
            nn.Sigmoid()
        )
        
        self.output_projection = nn.Sequential(
            nn.Linear(visual_dim * 2, visual_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1)
        )
    
    def forward(self, visual_features: torch.Tensor, 
                graph_features: torch.Tensor) -> torch.Tensor:
        """Fuse visual and graph features."""
        # Project to same dimension
        visual_proj = self.visual_projection(visual_features)
        graph_proj = self.graph_projection(graph_features)
        
        # Gated fusion
        combined = torch.cat([visual_proj, graph_proj], dim=1)
        gate = self.fusion_gate(combined)
        
        # Apply gate and combine
        gated_visual = gate * visual_proj
        gated_graph = (1 - gate) * graph_proj
        
        fused = torch.cat([gated_visual, gated_graph], dim=1)
        output = self.output_projection(fused)
        
        return output


class ATAGModelWithPretraining(ATAGModel):
    """
    ATAG model with contrastive pretraining capabilities.
    Extends base model with contrastive learning objectives.
    """
    
    def __init__(self, config: Dict, vocab_size: int, vocab: Dict[str, int]):
        super(ATAGModelWithPretraining, self).__init__(config, vocab_size, vocab)
        
        # Contrastive learning components
        self.contrastive_projection = nn.Sequential(
            nn.Linear(config['visual_encoder']['feature_dim'], 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 128)
        )
        
        self.temperature = nn.Parameter(torch.tensor(0.07))
        
    def contrastive_loss(self, visual_features: torch.Tensor,
                        graph_features: torch.Tensor) -> torch.Tensor:
        """Compute contrastive loss between visual and graph features."""
        # Project features
        visual_proj = F.normalize(self.contrastive_projection(visual_features), dim=1)
        graph_proj = F.normalize(self.contrastive_projection(graph_features), dim=1)
        
        # Compute similarity matrix
        similarity = torch.matmul(visual_proj, graph_proj.T) / self.temperature
        
        # Contrastive loss (InfoNCE)
        batch_size = visual_features.size(0)
        labels = torch.arange(batch_size, device=visual_features.device)
        
        loss_v2g = F.cross_entropy(similarity, labels)
        loss_g2v = F.cross_entropy(similarity.T, labels)
        
        return (loss_v2g + loss_g2v) / 2


def create_atag_model(config: Dict, vocab_size: int, vocab: Dict[str, int],
                     with_pretraining: bool = False) -> nn.Module:
    """Factory function to create ATAG model."""
    if with_pretraining:
        return ATAGModelWithPretraining(config, vocab_size, vocab)
    else:
        return ATAGModel(config, vocab_size, vocab)

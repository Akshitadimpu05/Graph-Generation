"""
Graph Encoder module using Graph Attention Networks (GAT) for learning
ATAG (Attributed Abnormality Graph) representations.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, GATv2Conv, global_mean_pool, global_max_pool
from torch_geometric.data import Data, Batch
from typing import Dict, List, Optional, Tuple
import math


class GraphAttentionEncoder(nn.Module):
    """
    Graph Attention Network encoder for ATAG representation learning.
    
    Features:
    - Multi-head attention mechanism
    - Hierarchical graph pooling
    - Node type-aware processing
    - Residual connections
    """
    
    def __init__(self, config: Dict):
        super(GraphAttentionEncoder, self).__init__()
        
        self.config = config
        self.node_feature_dim = config['graph']['node_feature_dim']
        self.hidden_dim = config['graph_encoder']['hidden_dim']
        self.num_layers = config['graph_encoder']['num_layers']
        self.num_heads = config['graph_encoder']['num_heads']
        self.dropout = config['graph_encoder']['dropout']
        self.use_residual = config['graph_encoder']['residual']
        
        # Input projection layer
        self.input_projection = nn.Linear(self.node_feature_dim, self.hidden_dim)
        
        # GAT layers
        self.gat_layers = nn.ModuleList()
        
        # First layer
        self.gat_layers.append(
            GATv2Conv(
                in_channels=self.hidden_dim,
                out_channels=self.hidden_dim // self.num_heads,
                heads=self.num_heads,
                dropout=self.dropout,
                concat=True,
                residual=self.use_residual
            )
        )
        
        # Hidden layers
        for _ in range(self.num_layers - 2):
            self.gat_layers.append(
                GATv2Conv(
                    in_channels=self.hidden_dim,
                    out_channels=self.hidden_dim // self.num_heads,
                    heads=self.num_heads,
                    dropout=self.dropout,
                    concat=True,
                    residual=self.use_residual
                )
            )
        
        # Final layer (no concatenation)
        if self.num_layers > 1:
            self.gat_layers.append(
                GATv2Conv(
                    in_channels=self.hidden_dim,
                    out_channels=self.hidden_dim,
                    heads=1,
                    dropout=self.dropout,
                    concat=False,
                    residual=self.use_residual
                )
            )
        
        # Node type embeddings
        self.node_type_embedding = nn.Embedding(2, self.hidden_dim)  # 2 types: abnormality, attribute
        
        # Graph-level pooling
        self.graph_pooling = HierarchicalPooling(self.hidden_dim)
        
        # Output projection
        self.output_projection = nn.Sequential(
            nn.Linear(self.hidden_dim * 2, self.hidden_dim),  # *2 for mean+max pooling
            nn.ReLU(inplace=True),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_dim, self.hidden_dim)
        )
        
        # Abnormality and attribute prediction heads
        num_abnormalities = len(config['atag']['abnormalities'])
        num_attributes = sum(len(attrs) for attrs in config['atag']['attributes'].values())
        
        self.abnormality_head = nn.Linear(self.hidden_dim, num_abnormalities)
        self.attribute_head = nn.Linear(self.hidden_dim, num_attributes)
        
    def forward(self, data: Data, return_attention: bool = False) -> Dict[str, torch.Tensor]:
        """
        Forward pass through the graph encoder.
        
        Args:
            data: PyTorch Geometric Data object containing ATAG
            return_attention: Whether to return attention weights
            
        Returns:
            Dictionary containing:
            - node_embeddings: Node-level embeddings
            - graph_embedding: Graph-level embedding
            - abnormality_logits: Abnormality predictions
            - attribute_logits: Attribute predictions
            - attention_weights: Attention weights if return_attention=True
        """
        x, edge_index, batch = data.x, data.edge_index, data.batch if hasattr(data, 'batch') else None
        
        # Handle empty graphs
        if x.size(0) == 0:
            return self._handle_empty_graph(batch)
        
        # Input projection
        x = self.input_projection(x)  # [num_nodes, hidden_dim]
        
        # Add node type embeddings if available
        if hasattr(data, 'node_types'):
            type_emb = self.node_type_embedding(data.node_types)
            x = x + type_emb
        
        attention_weights = []
        
        # Apply GAT layers
        for i, gat_layer in enumerate(self.gat_layers):
            if return_attention and i == len(self.gat_layers) - 1:
                # Return attention from the last layer
                x, (edge_index_att, att) = gat_layer(x, edge_index, return_attention_weights=True)
                attention_weights.append((edge_index_att, att))
            else:
                x = gat_layer(x, edge_index)
            
            # Apply activation and dropout (except for the last layer)
            if i < len(self.gat_layers) - 1:
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        
        node_embeddings = x  # [num_nodes, hidden_dim]
        
        # Graph-level pooling
        if batch is None:
            # Single graph
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        
        graph_embedding = self.graph_pooling(node_embeddings, batch)
        graph_embedding = self.output_projection(graph_embedding)
        
        # Predictions
        abnormality_logits = self.abnormality_head(graph_embedding)
        attribute_logits = self.attribute_head(graph_embedding)
        
        output = {
            'node_embeddings': node_embeddings,
            'graph_embedding': graph_embedding,
            'abnormality_logits': abnormality_logits,
            'attribute_logits': attribute_logits
        }
        
        if return_attention and attention_weights:
            output['attention_weights'] = attention_weights
        
        return output
    
    def _handle_empty_graph(self, batch: Optional[torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Handle empty graphs by returning zero embeddings."""
        device = next(self.parameters()).device
        
        if batch is None:
            batch_size = 1
        else:
            batch_size = batch.max().item() + 1
        
        return {
            'node_embeddings': torch.zeros((0, self.hidden_dim), device=device),
            'graph_embedding': torch.zeros((batch_size, self.hidden_dim), device=device),
            'abnormality_logits': torch.zeros((batch_size, len(self.config['atag']['abnormalities'])), device=device),
            'attribute_logits': torch.zeros((batch_size, sum(len(attrs) for attrs in self.config['atag']['attributes'].values())), device=device)
        }


class HierarchicalPooling(nn.Module):
    """Hierarchical pooling for graph-level representations."""
    
    def __init__(self, hidden_dim: int):
        super(HierarchicalPooling, self).__init__()
        self.hidden_dim = hidden_dim
        
    def forward(self, x: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        """
        Apply hierarchical pooling to get graph-level representations.
        
        Args:
            x: Node embeddings [num_nodes, hidden_dim]
            batch: Batch indices [num_nodes]
            
        Returns:
            Graph-level embeddings [batch_size, hidden_dim * 2]
        """
        # Global mean and max pooling
        mean_pool = global_mean_pool(x, batch)  # [batch_size, hidden_dim]
        max_pool = global_max_pool(x, batch)    # [batch_size, hidden_dim]
        
        # Concatenate pooled representations
        graph_repr = torch.cat([mean_pool, max_pool], dim=1)  # [batch_size, hidden_dim * 2]
        
        return graph_repr


class GraphTransformerEncoder(nn.Module):
    """
    Alternative graph encoder using Transformer architecture.
    Can be used as a drop-in replacement for GAT encoder.
    """
    
    def __init__(self, config: Dict):
        super(GraphTransformerEncoder, self).__init__()
        
        self.config = config
        self.hidden_dim = config['graph_encoder']['hidden_dim']
        self.num_layers = config['graph_encoder']['num_layers']
        self.num_heads = config['graph_encoder']['num_heads']
        self.dropout = config['graph_encoder']['dropout']
        
        # Input projection
        self.input_projection = nn.Linear(config['graph']['node_feature_dim'], self.hidden_dim)
        
        # Positional encoding for graphs
        self.pos_encoding = GraphPositionalEncoding(self.hidden_dim)
        
        # Transformer layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.hidden_dim,
            nhead=self.num_heads,
            dim_feedforward=self.hidden_dim * 4,
            dropout=self.dropout,
            activation='relu',
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=self.num_layers)
        
        # Graph pooling
        self.graph_pooling = HierarchicalPooling(self.hidden_dim)
        
        # Output heads
        num_abnormalities = len(config['atag']['abnormalities'])
        num_attributes = sum(len(attrs) for attrs in config['atag']['attributes'].values())
        
        self.abnormality_head = nn.Linear(self.hidden_dim * 2, num_abnormalities)
        self.attribute_head = nn.Linear(self.hidden_dim * 2, num_attributes)
    
    def forward(self, data: Data) -> Dict[str, torch.Tensor]:
        """Forward pass through graph transformer."""
        x, batch = data.x, data.batch if hasattr(data, 'batch') else None
        
        if x.size(0) == 0:
            return self._handle_empty_graph(batch)
        
        # Input projection
        x = self.input_projection(x)
        
        # Add positional encoding
        x = self.pos_encoding(x, data.edge_index)
        
        # Reshape for transformer (assume single graph for now)
        if batch is None:
            x = x.unsqueeze(0)  # [1, num_nodes, hidden_dim]
            batch = torch.zeros(x.size(1), dtype=torch.long, device=x.device)
        
        # Apply transformer
        x = self.transformer(x)  # [batch_size, num_nodes, hidden_dim]
        x = x.squeeze(0)  # [num_nodes, hidden_dim]
        
        # Graph pooling
        graph_embedding = self.graph_pooling(x, batch)
        
        # Predictions
        abnormality_logits = self.abnormality_head(graph_embedding)
        attribute_logits = self.attribute_head(graph_embedding)
        
        return {
            'node_embeddings': x,
            'graph_embedding': graph_embedding,
            'abnormality_logits': abnormality_logits,
            'attribute_logits': attribute_logits
        }
    
    def _handle_empty_graph(self, batch: Optional[torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Handle empty graphs."""
        device = next(self.parameters()).device
        batch_size = 1 if batch is None else batch.max().item() + 1
        
        return {
            'node_embeddings': torch.zeros((0, self.hidden_dim), device=device),
            'graph_embedding': torch.zeros((batch_size, self.hidden_dim * 2), device=device),
            'abnormality_logits': torch.zeros((batch_size, len(self.config['atag']['abnormalities'])), device=device),
            'attribute_logits': torch.zeros((batch_size, sum(len(attrs) for attrs in self.config['atag']['attributes'].values())), device=device)
        }


class GraphPositionalEncoding(nn.Module):
    """Positional encoding for graph nodes based on graph structure."""
    
    def __init__(self, hidden_dim: int):
        super(GraphPositionalEncoding, self).__init__()
        self.hidden_dim = hidden_dim
        
    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """Add positional encoding to node features."""
        # Simple degree-based positional encoding
        num_nodes = x.size(0)
        device = x.device
        
        if edge_index.size(1) > 0:
            # Calculate node degrees
            degrees = torch.zeros(num_nodes, device=device)
            degrees.scatter_add_(0, edge_index[0], torch.ones(edge_index.size(1), device=device))
            degrees.scatter_add_(0, edge_index[1], torch.ones(edge_index.size(1), device=device))
            
            # Create positional encoding based on degrees
            pos_enc = torch.zeros(num_nodes, self.hidden_dim, device=device)
            for i in range(self.hidden_dim):
                pos_enc[:, i] = torch.sin(degrees / (10000 ** (2 * i / self.hidden_dim)))
        else:
            pos_enc = torch.zeros(num_nodes, self.hidden_dim, device=device)
        
        return x + pos_enc


def create_graph_encoder(config: Dict, encoder_type: str = "gat") -> nn.Module:
    """Factory function to create graph encoder."""
    if encoder_type.lower() == "gat":
        return GraphAttentionEncoder(config)
    elif encoder_type.lower() == "transformer":
        return GraphTransformerEncoder(config)
    else:
        raise ValueError(f"Unknown encoder type: {encoder_type}")


# Loss function for graph encoder
class GraphEncoderLoss(nn.Module):
    """Loss function for graph encoder training."""
    
    def __init__(self, config: Dict):
        super(GraphEncoderLoss, self).__init__()
        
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
        """Compute graph encoder loss."""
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

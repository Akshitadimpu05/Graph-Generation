"""
Decoder modules for generating radiology reports from ATAG representations.
Includes hierarchical LSTM and Transformer-based decoders with attention mechanisms.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional
import math
import numpy as np


class HierarchicalLSTMDecoder(nn.Module):
    """
    Hierarchical LSTM decoder with sentence-level and word-level LSTMs.
    Incorporates ATAG-guided attention mechanisms (HAT + GATE).
    """
    
    def __init__(self, config: Dict, vocab_size: int):
        super(HierarchicalLSTMDecoder, self).__init__()
        
        self.config = config
        self.vocab_size = vocab_size
        self.sentence_hidden_dim = config['decoder']['lstm']['sentence_hidden_dim']
        self.word_hidden_dim = config['decoder']['lstm']['word_hidden_dim']
        self.attention_dim = config['decoder']['lstm']['attention_dim']
        self.max_seq_length = config['decoder']['lstm']['max_seq_length']
        self.max_sent_length = config['decoder']['lstm']['max_sent_length']
        self.dropout = config['decoder']['lstm']['dropout']
        
        # Graph feature dimension from encoder
        self.graph_feature_dim = config['graph_encoder']['hidden_dim']
        self.visual_feature_dim = config['visual_encoder']['feature_dim']
        
        # Word embeddings
        self.word_embedding = nn.Embedding(vocab_size, self.word_hidden_dim)
        self.word_dropout = nn.Dropout(self.dropout)
        
        # Sentence-level LSTM
        self.sentence_lstm = nn.LSTM(
            input_size=self.graph_feature_dim + self.visual_feature_dim,
            hidden_size=self.sentence_hidden_dim,
            num_layers=1,
            batch_first=True,
            dropout=self.dropout if self.sentence_hidden_dim > 1 else 0
        )
        
        # Word-level LSTM
        self.word_lstm = nn.LSTM(
            input_size=self.word_hidden_dim + self.sentence_hidden_dim + self.attention_dim,
            hidden_size=self.word_hidden_dim,
            num_layers=2,
            batch_first=True,
            dropout=self.dropout
        )
        
        # Attention mechanisms
        self.visual_attention = VisualAttention(
            visual_dim=self.visual_feature_dim,
            hidden_dim=self.word_hidden_dim,
            attention_dim=self.attention_dim
        )
        
        self.graph_attention = GraphAttention(
            graph_dim=self.graph_feature_dim,
            hidden_dim=self.word_hidden_dim,
            attention_dim=self.attention_dim
        )
        
        # HAT (Hierarchical ATtention) mechanism
        self.hat_mechanism = HATMechanism(
            sentence_dim=self.sentence_hidden_dim,
            word_dim=self.word_hidden_dim,
            attention_dim=self.attention_dim
        )
        
        # GATE mechanism for multi-modal fusion
        self.gate_mechanism = GATEMechanism(
            visual_dim=self.attention_dim,
            graph_dim=self.attention_dim,
            hidden_dim=self.word_hidden_dim
        )
        
        # Output projection
        self.output_projection = nn.Sequential(
            nn.Linear(self.word_hidden_dim, self.word_hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(self.dropout),
            nn.Linear(self.word_hidden_dim // 2, vocab_size)
        )
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize model weights."""
        # Initialize word embeddings
        nn.init.uniform_(self.word_embedding.weight, -0.1, 0.1)
        
        # Initialize LSTM weights
        for name, param in self.sentence_lstm.named_parameters():
            if 'weight' in name:
                nn.init.orthogonal_(param)
            elif 'bias' in name:
                nn.init.constant_(param, 0)
        
        for name, param in self.word_lstm.named_parameters():
            if 'weight' in name:
                nn.init.orthogonal_(param)
            elif 'bias' in name:
                nn.init.constant_(param, 0)
    
    def forward(self, visual_features: torch.Tensor, graph_features: torch.Tensor,
                spatial_features: torch.Tensor, node_features: torch.Tensor,
                target_sequences: Optional[torch.Tensor] = None,
                max_length: Optional[int] = None) -> Dict[str, torch.Tensor]:
        """
        Forward pass through hierarchical LSTM decoder.
        
        Args:
            visual_features: Global visual features [batch_size, visual_dim]
            graph_features: Graph-level features [batch_size, graph_dim]
            spatial_features: Spatial visual features [batch_size, visual_dim, 7, 7]
            node_features: Node-level graph features [batch_size, max_nodes, graph_dim]
            target_sequences: Target sequences for training [batch_size, seq_len]
            max_length: Maximum generation length for inference
            
        Returns:
            Dictionary containing logits, attention weights, and generated sequences
        """
        batch_size = visual_features.size(0)
        device = visual_features.device
        
        if target_sequences is not None:
            # Training mode
            return self._forward_train(
                visual_features, graph_features, spatial_features, 
                node_features, target_sequences
            )
        else:
            # Inference mode
            max_len = max_length or self.max_seq_length
            return self._forward_inference(
                visual_features, graph_features, spatial_features,
                node_features, max_len
            )
    
    def _forward_train(self, visual_features: torch.Tensor, graph_features: torch.Tensor,
                      spatial_features: torch.Tensor, node_features: torch.Tensor,
                      target_sequences: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Training forward pass with teacher forcing."""
        batch_size, seq_len = target_sequences.size()
        
        # Combine visual and graph features for sentence-level context
        combined_features = torch.cat([visual_features, graph_features], dim=1)
        combined_features = combined_features.unsqueeze(1).repeat(1, seq_len, 1)
        
        # Sentence-level LSTM
        sentence_outputs, _ = self.sentence_lstm(combined_features)
        
        # Prepare word embeddings (shift right for teacher forcing)
        word_inputs = target_sequences[:, :-1]  # Remove last token
        word_embeddings = self.word_embedding(word_inputs)
        word_embeddings = self.word_dropout(word_embeddings)
        
        # Word-level generation
        all_logits = []
        all_visual_attention = []
        all_graph_attention = []
        
        # Initialize word LSTM hidden state
        word_hidden = self._init_hidden(batch_size, self.word_hidden_dim, 2)
        
        for t in range(seq_len - 1):
            # Current word embedding and sentence context
            word_emb = word_embeddings[:, t]  # [batch_size, word_hidden_dim]
            sent_context = sentence_outputs[:, t]  # [batch_size, sentence_hidden_dim]
            
            # Apply attention mechanisms
            visual_context, visual_att = self.visual_attention(
                spatial_features, word_hidden[0][-1]
            )
            graph_context, graph_att = self.graph_attention(
                node_features, word_hidden[0][-1]
            )
            
            # Apply HAT mechanism
            hat_context = self.hat_mechanism(sent_context, word_hidden[0][-1])
            
            # Apply GATE mechanism for multi-modal fusion
            fused_context = self.gate_mechanism(visual_context, graph_context, word_hidden[0][-1])
            
            # Combine all contexts
            lstm_input = torch.cat([word_emb, sent_context, fused_context], dim=1)
            lstm_input = lstm_input.unsqueeze(1)
            
            # Word LSTM step
            lstm_output, word_hidden = self.word_lstm(lstm_input, word_hidden)
            lstm_output = lstm_output.squeeze(1)
            
            # Generate logits
            logits = self.output_projection(lstm_output)
            all_logits.append(logits)
            all_visual_attention.append(visual_att)
            all_graph_attention.append(graph_att)
        
        # Stack outputs
        logits = torch.stack(all_logits, dim=1)  # [batch_size, seq_len-1, vocab_size]
        visual_attention = torch.stack(all_visual_attention, dim=1)
        graph_attention = torch.stack(all_graph_attention, dim=1)
        
        return {
            'logits': logits,
            'visual_attention': visual_attention,
            'graph_attention': graph_attention
        }
    
    def _forward_inference(self, visual_features: torch.Tensor, graph_features: torch.Tensor,
                          spatial_features: torch.Tensor, node_features: torch.Tensor,
                          max_length: int) -> Dict[str, torch.Tensor]:
        """Inference forward pass with beam search or greedy decoding."""
        batch_size = visual_features.size(0)
        device = visual_features.device
        
        # Combine features for sentence context
        combined_features = torch.cat([visual_features, graph_features], dim=1)
        combined_features = combined_features.unsqueeze(1).repeat(1, max_length, 1)
        
        # Sentence-level LSTM
        sentence_outputs, _ = self.sentence_lstm(combined_features)
        
        # Initialize generation
        generated_sequences = []
        current_word = torch.zeros(batch_size, dtype=torch.long, device=device)  # <SOS> token
        word_hidden = self._init_hidden(batch_size, self.word_hidden_dim, 2)
        
        all_logits = []
        all_visual_attention = []
        all_graph_attention = []
        
        for t in range(max_length):
            # Word embedding
            word_emb = self.word_embedding(current_word)
            word_emb = self.word_dropout(word_emb)
            
            # Sentence context
            sent_context = sentence_outputs[:, t]
            
            # Apply attention mechanisms
            visual_context, visual_att = self.visual_attention(
                spatial_features, word_hidden[0][-1]
            )
            graph_context, graph_att = self.graph_attention(
                node_features, word_hidden[0][-1]
            )
            
            # Apply HAT and GATE mechanisms
            hat_context = self.hat_mechanism(sent_context, word_hidden[0][-1])
            fused_context = self.gate_mechanism(visual_context, graph_context, word_hidden[0][-1])
            
            # LSTM input
            lstm_input = torch.cat([word_emb, sent_context, fused_context], dim=1)
            lstm_input = lstm_input.unsqueeze(1)
            
            # LSTM step
            lstm_output, word_hidden = self.word_lstm(lstm_input, word_hidden)
            lstm_output = lstm_output.squeeze(1)
            
            # Generate logits and next word
            logits = self.output_projection(lstm_output)
            current_word = torch.argmax(logits, dim=1)
            
            generated_sequences.append(current_word)
            all_logits.append(logits)
            all_visual_attention.append(visual_att)
            all_graph_attention.append(graph_att)
        
        # Stack outputs
        generated_sequences = torch.stack(generated_sequences, dim=1)
        logits = torch.stack(all_logits, dim=1)
        visual_attention = torch.stack(all_visual_attention, dim=1)
        graph_attention = torch.stack(all_graph_attention, dim=1)
        
        return {
            'generated_sequences': generated_sequences,
            'logits': logits,
            'visual_attention': visual_attention,
            'graph_attention': graph_attention
        }
    
    def _init_hidden(self, batch_size: int, hidden_dim: int, num_layers: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Initialize LSTM hidden states."""
        device = next(self.parameters()).device
        h0 = torch.zeros(num_layers, batch_size, hidden_dim, device=device)
        c0 = torch.zeros(num_layers, batch_size, hidden_dim, device=device)
        return (h0, c0)


class VisualAttention(nn.Module):
    """Visual attention mechanism for spatial features."""
    
    def __init__(self, visual_dim: int, hidden_dim: int, attention_dim: int):
        super(VisualAttention, self).__init__()
        
        self.visual_projection = nn.Linear(visual_dim, attention_dim)
        self.hidden_projection = nn.Linear(hidden_dim, attention_dim)
        self.attention_projection = nn.Linear(attention_dim, 1)
        self.context_projection = nn.Linear(visual_dim, attention_dim)
        
    def forward(self, spatial_features: torch.Tensor, 
                hidden_state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply visual attention to spatial features.
        
        Args:
            spatial_features: [batch_size, visual_dim, H, W]
            hidden_state: [batch_size, hidden_dim]
            
        Returns:
            context_vector: [batch_size, attention_dim]
            attention_weights: [batch_size, H, W]
        """
        batch_size, visual_dim, H, W = spatial_features.size()
        
        # Flatten spatial features
        spatial_flat = spatial_features.view(batch_size, visual_dim, H * W)
        spatial_flat = spatial_flat.permute(0, 2, 1)  # [batch_size, H*W, visual_dim]
        
        # Project features
        visual_proj = self.visual_projection(spatial_flat)  # [batch_size, H*W, attention_dim]
        hidden_proj = self.hidden_projection(hidden_state).unsqueeze(1)  # [batch_size, 1, attention_dim]
        
        # Compute attention scores
        attention_input = torch.tanh(visual_proj + hidden_proj)
        attention_scores = self.attention_projection(attention_input)  # [batch_size, H*W, 1]
        attention_weights = F.softmax(attention_scores, dim=1)  # [batch_size, H*W, 1]
        
        # Compute context vector
        context_vector = torch.sum(spatial_flat * attention_weights, dim=1)  # [batch_size, visual_dim]
        context_vector = self.context_projection(context_vector)  # [batch_size, attention_dim]
        
        # Reshape attention weights
        attention_weights = attention_weights.squeeze(2).view(batch_size, H, W)
        
        return context_vector, attention_weights


class GraphAttention(nn.Module):
    """Graph attention mechanism for node features."""
    
    def __init__(self, graph_dim: int, hidden_dim: int, attention_dim: int):
        super(GraphAttention, self).__init__()
        
        self.graph_projection = nn.Linear(graph_dim, attention_dim)
        self.hidden_projection = nn.Linear(hidden_dim, attention_dim)
        self.attention_projection = nn.Linear(attention_dim, 1)
        self.context_projection = nn.Linear(graph_dim, attention_dim)
        
    def forward(self, node_features: torch.Tensor,
                hidden_state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply graph attention to node features.
        
        Args:
            node_features: [batch_size, num_nodes, graph_dim]
            hidden_state: [batch_size, hidden_dim]
            
        Returns:
            context_vector: [batch_size, attention_dim]
            attention_weights: [batch_size, num_nodes]
        """
        # Project features
        graph_proj = self.graph_projection(node_features)  # [batch_size, num_nodes, attention_dim]
        hidden_proj = self.hidden_projection(hidden_state).unsqueeze(1)  # [batch_size, 1, attention_dim]
        
        # Compute attention scores
        attention_input = torch.tanh(graph_proj + hidden_proj)
        attention_scores = self.attention_projection(attention_input)  # [batch_size, num_nodes, 1]
        attention_weights = F.softmax(attention_scores, dim=1)  # [batch_size, num_nodes, 1]
        
        # Compute context vector
        context_vector = torch.sum(node_features * attention_weights, dim=1)  # [batch_size, graph_dim]
        context_vector = self.context_projection(context_vector)  # [batch_size, attention_dim]
        
        attention_weights = attention_weights.squeeze(2)  # [batch_size, num_nodes]
        
        return context_vector, attention_weights


class HATMechanism(nn.Module):
    """Hierarchical ATtention mechanism."""
    
    def __init__(self, sentence_dim: int, word_dim: int, attention_dim: int):
        super(HATMechanism, self).__init__()
        
        self.sentence_projection = nn.Linear(sentence_dim, attention_dim)
        self.word_projection = nn.Linear(word_dim, attention_dim)
        self.gate = nn.Linear(attention_dim, attention_dim)
        
    def forward(self, sentence_context: torch.Tensor, word_hidden: torch.Tensor) -> torch.Tensor:
        """Apply hierarchical attention."""
        sent_proj = self.sentence_projection(sentence_context)
        word_proj = self.word_projection(word_hidden)
        
        combined = torch.tanh(sent_proj + word_proj)
        gate_weights = torch.sigmoid(self.gate(combined))
        
        return gate_weights * combined


class GATEMechanism(nn.Module):
    """GATE mechanism for multi-modal fusion."""
    
    def __init__(self, visual_dim: int, graph_dim: int, hidden_dim: int):
        super(GATEMechanism, self).__init__()
        
        self.visual_gate = nn.Linear(visual_dim + hidden_dim, visual_dim)
        self.graph_gate = nn.Linear(graph_dim + hidden_dim, graph_dim)
        self.fusion = nn.Linear(visual_dim + graph_dim, visual_dim)
        
    def forward(self, visual_context: torch.Tensor, graph_context: torch.Tensor,
                hidden_state: torch.Tensor) -> torch.Tensor:
        """Apply gating mechanism for multi-modal fusion."""
        # Visual gate
        visual_input = torch.cat([visual_context, hidden_state], dim=1)
        visual_gate = torch.sigmoid(self.visual_gate(visual_input))
        gated_visual = visual_gate * visual_context
        
        # Graph gate
        graph_input = torch.cat([graph_context, hidden_state], dim=1)
        graph_gate = torch.sigmoid(self.graph_gate(graph_input))
        gated_graph = graph_gate * graph_context
        
        # Fusion
        fused = torch.cat([gated_visual, gated_graph], dim=1)
        output = self.fusion(fused)
        
        return output


def create_decoder(config: Dict, vocab_size: int, decoder_type: str = "hierarchical_lstm") -> nn.Module:
    """Factory function to create decoder."""
    if decoder_type == "hierarchical_lstm":
        return HierarchicalLSTMDecoder(config, vocab_size)
    else:
        raise ValueError(f"Unknown decoder type: {decoder_type}")

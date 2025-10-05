"""
ATAG (Attributed Abnormality Graph) utilities for constructing and managing
abnormality graphs from radiology reports and images.
"""

import torch
import networkx as nx
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
import re
from dataclasses import dataclass
from torch_geometric.data import Data
import spacy
from collections import defaultdict


@dataclass
class ATAGNode:
    """Represents a node in the ATAG."""
    node_id: str
    node_type: str  # 'abnormality' or 'attribute'
    label: str
    features: torch.Tensor
    confidence: float = 1.0


@dataclass
class ATAGEdge:
    """Represents an edge in the ATAG."""
    source: str
    target: str
    edge_type: str  # 'modify', 'located_at', etc.
    weight: float = 1.0


class ATAGConstructor:
    """Constructs ATAG from radiology reports and visual features."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.abnormalities = config['atag']['abnormalities']
        self.attributes = config['atag']['attributes']
        
        # Load spaCy model for NLP processing
        try:
            self.nlp = spacy.load("en_core_web_sm")
        except OSError:
            print("Please install spaCy English model: python -m spacy download en_core_web_sm")
            raise
        
        # Initialize abnormality and attribute vocabularies
        self._build_vocabularies()
        
    def _build_vocabularies(self):
        """Build vocabularies for abnormalities and attributes."""
        self.abnormality_vocab = {abnorm: idx for idx, abnorm in enumerate(self.abnormalities)}
        
        self.attribute_vocab = {}
        idx = 0
        for attr_type, values in self.attributes.items():
            for value in values:
                self.attribute_vocab[f"{attr_type}_{value}"] = idx
                idx += 1
                
        self.vocab_size = len(self.abnormality_vocab) + len(self.attribute_vocab)
        
    def extract_abnormalities_from_text(self, report_text: str) -> List[str]:
        """Extract abnormalities mentioned in the report text."""
        doc = self.nlp(report_text.lower())
        found_abnormalities = []
        
        for abnormality in self.abnormalities:
            # Simple pattern matching - can be enhanced with more sophisticated NER
            if abnormality.replace('_', ' ') in report_text.lower():
                found_abnormalities.append(abnormality)
                
        return found_abnormalities
    
    def extract_attributes_from_text(self, report_text: str) -> Dict[str, List[str]]:
        """Extract attributes (location, severity, etc.) from report text."""
        doc = self.nlp(report_text.lower())
        found_attributes = defaultdict(list)
        
        for attr_type, values in self.attributes.items():
            for value in values:
                pattern = value.replace('_', ' ')
                if pattern in report_text.lower():
                    found_attributes[attr_type].append(value)
                    
        return dict(found_attributes)
    
    def construct_atag_from_report(self, report_text: str, visual_features: torch.Tensor) -> Data:
        """Construct ATAG from radiology report and visual features."""
        # Extract abnormalities and attributes
        abnormalities = self.extract_abnormalities_from_text(report_text)
        attributes = self.extract_attributes_from_text(report_text)
        
        # Create nodes
        nodes = []
        node_features = []
        node_types = []
        
        # Add abnormality nodes
        for abnorm in abnormalities:
            node_id = f"abnorm_{abnorm}"
            # Create node features (can be enhanced with pre-trained embeddings)
            feat = torch.zeros(self.config['graph']['node_feature_dim'])
            feat[self.abnormality_vocab[abnorm]] = 1.0
            
            nodes.append(ATAGNode(
                node_id=node_id,
                node_type="abnormality",
                label=abnorm,
                features=feat
            ))
            node_features.append(feat)
            node_types.append(0)  # 0 for abnormality
            
        # Add attribute nodes
        for attr_type, attr_values in attributes.items():
            for attr_value in attr_values:
                node_id = f"attr_{attr_type}_{attr_value}"
                feat = torch.zeros(self.config['graph']['node_feature_dim'])
                attr_key = f"{attr_type}_{attr_value}"
                if attr_key in self.attribute_vocab:
                    feat[len(self.abnormality_vocab) + self.attribute_vocab[attr_key]] = 1.0
                
                nodes.append(ATAGNode(
                    node_id=node_id,
                    node_type="attribute",
                    label=f"{attr_type}_{attr_value}",
                    features=feat
                ))
                node_features.append(feat)
                node_types.append(1)  # 1 for attribute
        
        # Create edges based on linguistic patterns and medical knowledge
        edges = self._create_edges(nodes, report_text)
        
        # Convert to PyTorch Geometric format
        return self._to_pyg_data(nodes, edges, visual_features)
    
    def _create_edges(self, nodes: List[ATAGNode], report_text: str) -> List[ATAGEdge]:
        """Create edges between nodes based on medical knowledge and text analysis."""
        edges = []
        
        # Simple heuristic: connect location attributes to abnormalities
        abnorm_nodes = [n for n in nodes if n.node_type == "abnormality"]
        attr_nodes = [n for n in nodes if n.node_type == "attribute"]
        
        for abnorm in abnorm_nodes:
            for attr in attr_nodes:
                # Connect location attributes to abnormalities
                if "location" in attr.label or "laterality" in attr.label:
                    edges.append(ATAGEdge(
                        source=attr.node_id,
                        target=abnorm.node_id,
                        edge_type="located_at",
                        weight=1.0
                    ))
                # Connect severity attributes to abnormalities
                elif "severity" in attr.label:
                    edges.append(ATAGEdge(
                        source=attr.node_id,
                        target=abnorm.node_id,
                        edge_type="modify",
                        weight=1.0
                    ))
        
        return edges
    
    def _to_pyg_data(self, nodes: List[ATAGNode], edges: List[ATAGEdge], 
                     visual_features: torch.Tensor) -> Data:
        """Convert ATAG to PyTorch Geometric Data format."""
        if not nodes:
            # Return empty graph if no nodes
            return Data(
                x=torch.zeros((1, self.config['graph']['node_feature_dim'])),
                edge_index=torch.zeros((2, 0), dtype=torch.long),
                visual_features=visual_features
            )
        
        # Node features
        x = torch.stack([node.features for node in nodes])
        
        # Edge indices
        if edges:
            node_id_to_idx = {node.node_id: idx for idx, node in enumerate(nodes)}
            edge_index = []
            edge_attr = []
            
            for edge in edges:
                if edge.source in node_id_to_idx and edge.target in node_id_to_idx:
                    source_idx = node_id_to_idx[edge.source]
                    target_idx = node_id_to_idx[edge.target]
                    edge_index.append([source_idx, target_idx])
                    
                    # Edge attributes (can be enhanced)
                    edge_feat = torch.zeros(self.config['graph']['edge_feature_dim'])
                    if edge.edge_type == "modify":
                        edge_feat[0] = 1.0
                    elif edge.edge_type == "located_at":
                        edge_feat[1] = 1.0
                    edge_attr.append(edge_feat)
            
            if edge_index:
                edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
                edge_attr = torch.stack(edge_attr)
            else:
                edge_index = torch.zeros((2, 0), dtype=torch.long)
                edge_attr = torch.zeros((0, self.config['graph']['edge_feature_dim']))
        else:
            edge_index = torch.zeros((2, 0), dtype=torch.long)
            edge_attr = torch.zeros((0, self.config['graph']['edge_feature_dim']))
        
        return Data(
            x=x,
            edge_index=edge_index,
            edge_attr=edge_attr,
            visual_features=visual_features,
            num_nodes=len(nodes)
        )


class ATAGVisualizer:
    """Visualizes ATAG using NetworkX and matplotlib."""
    
    def __init__(self):
        pass
    
    def visualize_atag(self, atag_data: Data, node_labels: Optional[List[str]] = None,
                      save_path: Optional[str] = None) -> nx.Graph:
        """Visualize ATAG as a NetworkX graph."""
        import matplotlib.pyplot as plt
        
        # Create NetworkX graph
        G = nx.Graph()
        
        # Add nodes
        num_nodes = atag_data.x.shape[0]
        for i in range(num_nodes):
            label = node_labels[i] if node_labels else f"Node_{i}"
            G.add_node(i, label=label)
        
        # Add edges
        edge_index = atag_data.edge_index
        for i in range(edge_index.shape[1]):
            source, target = edge_index[:, i].tolist()
            G.add_edge(source, target)
        
        # Visualize
        plt.figure(figsize=(12, 8))
        pos = nx.spring_layout(G, k=2, iterations=50)
        
        # Draw nodes with different colors for different types
        node_colors = ['lightblue' if i < len(G.nodes()) // 2 else 'lightcoral' 
                      for i in range(len(G.nodes()))]
        
        nx.draw(G, pos, node_color=node_colors, node_size=1000, 
                with_labels=True, font_size=8, font_weight='bold')
        
        # Add labels if provided
        if node_labels:
            labels = {i: node_labels[i] for i in range(len(node_labels))}
            nx.draw_networkx_labels(G, pos, labels, font_size=6)
        
        plt.title("Attributed Abnormality Graph (ATAG)")
        plt.axis('off')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
        return G


def create_dummy_atag(config: Dict[str, Any]) -> Data:
    """Create a dummy ATAG for testing purposes."""
    # Create dummy visual features
    visual_features = torch.randn(1024)
    
    # Create dummy report
    dummy_report = "There is pneumonia in the left lung with moderate severity. " \
                  "Pleural effusion is also present bilaterally."
    
    # Create ATAG constructor and generate ATAG
    constructor = ATAGConstructor(config)
    atag = constructor.construct_atag_from_report(dummy_report, visual_features)
    
    return atag

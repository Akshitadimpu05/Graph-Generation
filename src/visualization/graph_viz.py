"""
Graph visualization utilities for ATAG (Attributed Abnormality Graph) visualization.
Includes interactive and static visualizations using NetworkX, Plotly, and Matplotlib.
"""

import networkx as nx
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import numpy as np
import torch
from torch_geometric.data import Data
from typing import Dict, List, Tuple, Optional, Any
import seaborn as sns
from matplotlib.patches import Rectangle
import io
import base64
from PIL import Image


class ATAGVisualizer:
    """Comprehensive ATAG visualization toolkit."""
    
    def __init__(self, config: Dict):
        self.config = config
        self.abnormalities = config['atag']['abnormalities']
        self.attributes = config['atag']['attributes']
        
        # Color schemes
        self.node_colors = {
            'abnormality': '#FF6B6B',  # Red
            'attribute': '#4ECDC4',    # Teal
            'location': '#45B7D1',     # Blue
            'severity': '#96CEB4',     # Green
            'laterality': '#FFEAA7'    # Yellow
        }
        
        self.edge_colors = {
            'modify': '#FF7675',
            'located_at': '#74B9FF',
            'related_to': '#A29BFE'
        }
    
    def visualize_atag_static(self, atag_data: Data, 
                            node_labels: Optional[List[str]] = None,
                            title: str = "Attributed Abnormality Graph",
                            save_path: Optional[str] = None,
                            figsize: Tuple[int, int] = (12, 8)) -> plt.Figure:
        """
        Create static visualization of ATAG using matplotlib.
        
        Args:
            atag_data: PyTorch Geometric Data object
            node_labels: Optional node labels
            title: Plot title
            save_path: Path to save the figure
            figsize: Figure size
            
        Returns:
            Matplotlib figure
        """
        fig, ax = plt.subplots(figsize=figsize)
        
        # Create NetworkX graph
        G = self._create_networkx_graph(atag_data, node_labels)
        
        if len(G.nodes()) == 0:
            ax.text(0.5, 0.5, 'Empty Graph', ha='center', va='center', 
                   transform=ax.transAxes, fontsize=16)
            ax.set_title(title)
            return fig
        
        # Layout
        pos = nx.spring_layout(G, k=2, iterations=50, seed=42)
        
        # Draw nodes by type
        node_types = nx.get_node_attributes(G, 'node_type')
        
        for node_type, color in self.node_colors.items():
            nodes_of_type = [node for node, ntype in node_types.items() 
                           if ntype == node_type or node_type in str(ntype)]
            if nodes_of_type:
                nx.draw_networkx_nodes(G, pos, nodelist=nodes_of_type, 
                                     node_color=color, node_size=800, 
                                     alpha=0.8, ax=ax)
        
        # Draw edges by type
        edge_types = nx.get_edge_attributes(G, 'edge_type')
        
        for edge_type, color in self.edge_colors.items():
            edges_of_type = [edge for edge, etype in edge_types.items() 
                           if etype == edge_type]
            if edges_of_type:
                nx.draw_networkx_edges(G, pos, edgelist=edges_of_type,
                                     edge_color=color, width=2, alpha=0.6, ax=ax)
        
        # Draw labels
        labels = nx.get_node_attributes(G, 'label')
        nx.draw_networkx_labels(G, pos, labels, font_size=8, font_weight='bold', ax=ax)
        
        # Create legend
        legend_elements = []
        for node_type, color in self.node_colors.items():
            legend_elements.append(plt.Line2D([0], [0], marker='o', color='w', 
                                            markerfacecolor=color, markersize=10, 
                                            label=node_type.replace('_', ' ').title()))
        
        ax.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(1.15, 1))
        
        ax.set_title(title, fontsize=16, fontweight='bold')
        ax.axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def visualize_atag_interactive(self, atag_data: Data,
                                 node_labels: Optional[List[str]] = None,
                                 title: str = "Interactive ATAG Visualization") -> go.Figure:
        """
        Create interactive visualization of ATAG using Plotly.
        
        Args:
            atag_data: PyTorch Geometric Data object
            node_labels: Optional node labels
            title: Plot title
            
        Returns:
            Plotly figure
        """
        # Create NetworkX graph
        G = self._create_networkx_graph(atag_data, node_labels)
        
        if len(G.nodes()) == 0:
            fig = go.Figure()
            fig.add_annotation(text="Empty Graph", x=0.5, y=0.5, 
                             showarrow=False, font=dict(size=20))
            fig.update_layout(title=title)
            return fig
        
        # Layout
        pos = nx.spring_layout(G, k=2, iterations=50, seed=42)
        
        # Extract node and edge information
        node_trace = self._create_node_trace(G, pos)
        edge_trace = self._create_edge_trace(G, pos)
        
        # Create figure
        fig = go.Figure(data=[edge_trace, node_trace],
                       layout=go.Layout(
                           title=title,
                           titlefont_size=16,
                           showlegend=False,
                           hovermode='closest',
                           margin=dict(b=20,l=5,r=5,t=40),
                           annotations=[ dict(
                               text="Hover over nodes for details",
                               showarrow=False,
                               xref="paper", yref="paper",
                               x=0.005, y=-0.002,
                               xanchor='left', yanchor='bottom',
                               font=dict(color="#888", size=12)
                           )],
                           xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                           yaxis=dict(showgrid=False, zeroline=False, showticklabels=False)
                       ))
        
        return fig
    
    def visualize_attention_maps(self, attention_weights: torch.Tensor,
                               node_labels: List[str],
                               sequence_length: int,
                               title: str = "Attention Weights Visualization") -> go.Figure:
        """
        Visualize attention weights over graph nodes during generation.
        
        Args:
            attention_weights: Attention weights [seq_len, num_nodes]
            node_labels: Labels for graph nodes
            sequence_length: Length of generated sequence
            title: Plot title
            
        Returns:
            Plotly heatmap figure
        """
        # Convert to numpy if tensor
        if isinstance(attention_weights, torch.Tensor):
            attention_weights = attention_weights.detach().cpu().numpy()
        
        # Create heatmap
        fig = go.Figure(data=go.Heatmap(
            z=attention_weights.T,  # Transpose for proper orientation
            x=list(range(sequence_length)),
            y=node_labels,
            colorscale='Viridis',
            showscale=True,
            colorbar=dict(title="Attention Weight")
        ))
        
        fig.update_layout(
            title=title,
            xaxis_title="Generation Step",
            yaxis_title="Graph Nodes",
            height=max(400, len(node_labels) * 20)
        )
        
        return fig
    
    def visualize_visual_attention(self, attention_maps: torch.Tensor,
                                 original_image: Optional[np.ndarray] = None,
                                 title: str = "Visual Attention Maps") -> go.Figure:
        """
        Visualize visual attention maps over image regions.
        
        Args:
            attention_maps: Attention maps [seq_len, H, W]
            original_image: Original image for overlay
            title: Plot title
            
        Returns:
            Plotly figure with attention visualization
        """
        if isinstance(attention_maps, torch.Tensor):
            attention_maps = attention_maps.detach().cpu().numpy()
        
        seq_len, H, W = attention_maps.shape
        
        # Create subplots
        cols = min(4, seq_len)
        rows = (seq_len + cols - 1) // cols
        
        fig = make_subplots(
            rows=rows, cols=cols,
            subplot_titles=[f"Step {i+1}" for i in range(seq_len)],
            specs=[[{"type": "image"}] * cols for _ in range(rows)]
        )
        
        for i in range(seq_len):
            row = i // cols + 1
            col = i % cols + 1
            
            # Normalize attention map
            att_map = attention_maps[i]
            att_map = (att_map - att_map.min()) / (att_map.max() - att_map.min() + 1e-8)
            
            # Create heatmap
            fig.add_trace(
                go.Heatmap(
                    z=att_map,
                    colorscale='Hot',
                    showscale=False,
                    hovertemplate='Attention: %{z:.3f}<extra></extra>'
                ),
                row=row, col=col
            )
        
        fig.update_layout(
            title=title,
            height=200 * rows,
            showlegend=False
        )
        
        return fig
    
    def create_atag_comparison(self, atag_data_list: List[Data],
                             labels: List[str],
                             title: str = "ATAG Comparison") -> go.Figure:
        """
        Compare multiple ATAGs side by side.
        
        Args:
            atag_data_list: List of ATAG data objects
            labels: Labels for each ATAG
            title: Plot title
            
        Returns:
            Plotly figure with multiple ATAGs
        """
        cols = min(3, len(atag_data_list))
        rows = (len(atag_data_list) + cols - 1) // cols
        
        fig = make_subplots(
            rows=rows, cols=cols,
            subplot_titles=labels,
            specs=[[{"type": "scatter"}] * cols for _ in range(rows)]
        )
        
        for i, (atag_data, label) in enumerate(zip(atag_data_list, labels)):
            row = i // cols + 1
            col = i % cols + 1
            
            # Create NetworkX graph
            G = self._create_networkx_graph(atag_data)
            
            if len(G.nodes()) == 0:
                fig.add_annotation(
                    text="Empty Graph",
                    x=0.5, y=0.5,
                    showarrow=False,
                    row=row, col=col
                )
                continue
            
            # Layout
            pos = nx.spring_layout(G, k=1, iterations=30, seed=42)
            
            # Add nodes
            node_x = [pos[node][0] for node in G.nodes()]
            node_y = [pos[node][1] for node in G.nodes()]
            node_text = [G.nodes[node].get('label', str(node)) for node in G.nodes()]
            
            fig.add_trace(
                go.Scatter(
                    x=node_x, y=node_y,
                    mode='markers+text',
                    text=node_text,
                    textposition="middle center",
                    marker=dict(size=20, color='lightblue'),
                    showlegend=False,
                    hovertemplate='%{text}<extra></extra>'
                ),
                row=row, col=col
            )
            
            # Add edges
            for edge in G.edges():
                x0, y0 = pos[edge[0]]
                x1, y1 = pos[edge[1]]
                
                fig.add_trace(
                    go.Scatter(
                        x=[x0, x1, None], y=[y0, y1, None],
                        mode='lines',
                        line=dict(color='gray', width=1),
                        showlegend=False,
                        hoverinfo='none'
                    ),
                    row=row, col=col
                )
        
        fig.update_layout(
            title=title,
            height=300 * rows,
            showlegend=False
        )
        
        # Remove axis ticks and labels
        fig.update_xaxes(showticklabels=False, showgrid=False, zeroline=False)
        fig.update_yaxes(showticklabels=False, showgrid=False, zeroline=False)
        
        return fig
    
    def _create_networkx_graph(self, atag_data: Data, 
                              node_labels: Optional[List[str]] = None) -> nx.Graph:
        """Create NetworkX graph from ATAG data."""
        G = nx.Graph()
        
        if atag_data.x.size(0) == 0:
            return G
        
        # Add nodes
        num_nodes = atag_data.x.size(0)
        for i in range(num_nodes):
            label = node_labels[i] if node_labels and i < len(node_labels) else f"Node_{i}"
            
            # Determine node type based on features or label
            node_type = self._determine_node_type(label)
            
            G.add_node(i, label=label, node_type=node_type)
        
        # Add edges
        if hasattr(atag_data, 'edge_index') and atag_data.edge_index.size(1) > 0:
            edge_index = atag_data.edge_index
            for i in range(edge_index.size(1)):
                source, target = edge_index[:, i].tolist()
                edge_type = self._determine_edge_type(source, target, G)
                G.add_edge(source, target, edge_type=edge_type)
        
        return G
    
    def _determine_node_type(self, label: str) -> str:
        """Determine node type from label."""
        label_lower = label.lower()
        
        if any(abnorm in label_lower for abnorm in self.abnormalities):
            return 'abnormality'
        elif 'location' in label_lower or any(loc in label_lower for loc in ['left', 'right', 'bilateral', 'lobe']):
            return 'location'
        elif 'severity' in label_lower or any(sev in label_lower for sev in ['mild', 'moderate', 'severe']):
            return 'severity'
        elif 'laterality' in label_lower:
            return 'laterality'
        else:
            return 'attribute'
    
    def _determine_edge_type(self, source: int, target: int, G: nx.Graph) -> str:
        """Determine edge type based on connected nodes."""
        source_type = G.nodes[source].get('node_type', 'unknown')
        target_type = G.nodes[target].get('node_type', 'unknown')
        
        if 'location' in source_type or 'location' in target_type:
            return 'located_at'
        elif 'severity' in source_type or 'severity' in target_type:
            return 'modify'
        else:
            return 'related_to'
    
    def _create_node_trace(self, G: nx.Graph, pos: Dict) -> go.Scatter:
        """Create Plotly trace for nodes."""
        node_x = []
        node_y = []
        node_text = []
        node_info = []
        node_colors = []
        
        for node in G.nodes():
            x, y = pos[node]
            node_x.append(x)
            node_y.append(y)
            
            # Node info
            node_data = G.nodes[node]
            label = node_data.get('label', str(node))
            node_type = node_data.get('node_type', 'unknown')
            
            node_text.append(label)
            node_info.append(f"Label: {label}<br>Type: {node_type}")
            
            # Node color
            color = self.node_colors.get(node_type, '#95A5A6')
            node_colors.append(color)
        
        return go.Scatter(
            x=node_x, y=node_y,
            mode='markers+text',
            text=node_text,
            textposition="middle center",
            hovertemplate='%{hovertext}<extra></extra>',
            hovertext=node_info,
            marker=dict(
                size=20,
                color=node_colors,
                line=dict(width=2, color='white')
            )
        )
    
    def _create_edge_trace(self, G: nx.Graph, pos: Dict) -> go.Scatter:
        """Create Plotly trace for edges."""
        edge_x = []
        edge_y = []
        
        for edge in G.edges():
            x0, y0 = pos[edge[0]]
            x1, y1 = pos[edge[1]]
            edge_x.extend([x0, x1, None])
            edge_y.extend([y0, y1, None])
        
        return go.Scatter(
            x=edge_x, y=edge_y,
            line=dict(width=2, color='#888'),
            hoverinfo='none',
            mode='lines'
        )
    
    def save_visualization(self, fig, save_path: str, format: str = 'png'):
        """Save visualization to file."""
        if isinstance(fig, plt.Figure):
            fig.savefig(save_path, format=format, dpi=300, bbox_inches='tight')
        elif isinstance(fig, go.Figure):
            if format.lower() == 'html':
                fig.write_html(save_path)
            else:
                fig.write_image(save_path, format=format, width=1200, height=800)


def create_atag_visualizer(config: Dict) -> ATAGVisualizer:
    """Factory function to create ATAG visualizer."""
    return ATAGVisualizer(config)

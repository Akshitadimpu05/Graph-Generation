# ATAG-based X-ray Report Generation

An Attributed Abnormality Graph (ATAG)-based system for generating radiology reports from chest X-ray images using PyTorch and PyTorch Geometric.

## 🎯 Project Overview

This project implements a novel approach to automated radiology report generation inspired by "Attributed Abnormality Graph Learning for Radiology Report Generation." The system consists of three main components:

1. **Visual Encoder**: DenseNet-121 pretrained on ImageNet/CheXpert for extracting visual features
2. **Graph Encoder**: Graph Attention Network (GAT) for learning ATAG representations  
3. **Decoder**: Hierarchical LSTM with attention mechanisms for generating medical reports

### Key Features

- **Multi-modal Learning**: Combines visual features with structured graph representations
- **Attention Mechanisms**: HAT (Hierarchical Attention) + GATE mechanisms for multi-modal fusion
- **Comprehensive Evaluation**: BLEU, ROUGE, CIDEr, CE-F1, and clinical metrics
- **Interactive Visualizations**: ATAG graphs, attention maps, and training curves
- **Two-Phase Training**: Separate training for encoders and decoder
- **GPU Optimized**: Mixed precision training with gradient clipping

## 🚀 Quick Start

### Option 1: Automated Setup (Recommended)
```bash
# Clone and setup everything automatically
git clone <repository-url>
cd Graph-Gen-GNN
python run_atag_pipeline.py --quick-demo
```

### Option 2: Manual Setup

#### 1. Environment Setup
```bash
# Create virtual environment
python setup.py

# Or manually:
python -m venv atag_env
source atag_env/bin/activate  # Windows: atag_env\Scripts\activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

#### 2. Dataset Preparation
```bash
# Download IU X-Ray dataset from Kaggle
kaggle datasets download -d raddar/chest-xrays-indiana-university
unzip chest-xrays-indiana-university.zip -d data/

# Or visit: https://www.kaggle.com/datasets/raddar/chest-xrays-indiana-university
```

#### 3. Training
```bash
# Phase 1: Train visual and graph encoders
python src/training/train_phase1.py --config configs/training_config.yaml

# Phase 2: Train report decoder  
python src/training/train_phase2.py --config configs/training_config.yaml \
       --phase1_checkpoint checkpoints/best_model.pth
```

#### 4. Evaluation
```bash
# Comprehensive evaluation
python src/evaluation/evaluate.py --model_path checkpoints/best_model.pth

# Generate sample reports
python src/generate_reports.py --model_path checkpoints/best_model.pth \
       --image_path path/to/xray.jpg --save_visualizations
```

## 📁 Project Structure

```
├── src/
│   ├── models/
│   │   ├── visual_encoder.py      # DenseNet-121 visual encoder
│   │   ├── graph_encoder.py       # GAT-based graph encoder  
│   │   ├── decoder.py            # Hierarchical LSTM decoder
│   │   └── atag_model.py         # Complete ATAG model
│   ├── data/
│   │   ├── dataset.py            # Dataset loaders
│   │   ├── preprocessing.py      # Data preprocessing
│   │   └── atag_utils.py         # ATAG construction utilities
│   ├── training/
│   │   ├── train_phase1.py       # Phase 1: Encoder training
│   │   ├── train_phase2.py       # Phase 2: Decoder training
│   │   └── trainer.py            # Training utilities
│   ├── evaluation/
│   │   ├── metrics.py            # Evaluation metrics
│   │   └── evaluate.py           # Evaluation scripts
│   ├── visualization/
│   │   ├── graph_viz.py          # Graph visualization
│   │   └── results_viz.py        # Results visualization
│   └── generate_reports.py       # Report generation script
├── configs/
│   ├── model_config.yaml         # Model configurations
│   └── training_config.yaml      # Training configurations
├── data/                         # Dataset directory
├── checkpoints/                  # Model checkpoints
├── outputs/                      # Generated outputs
├── notebooks/                    # Jupyter notebooks
├── setup.py                      # Project setup script
├── run_atag_pipeline.py          # Complete pipeline runner
└── requirements.txt              # Dependencies
```

## 🔧 Advanced Usage

### Custom Training Configuration
```bash
# Modify configs/training_config.yaml for custom settings
python src/training/train_phase1.py --config my_custom_config.yaml
```

### Batch Report Generation
```bash
# Generate reports for entire directory
python src/generate_reports.py --model_path checkpoints/best_model.pth \
       --image_dir data/test_images/ --save_visualizations
```

### Interactive Exploration
```bash
# Start Jupyter notebook for interactive analysis
jupyter notebook notebooks/atag_exploration.ipynb
```

### Pipeline Steps
```bash
# Run specific pipeline steps
python run_atag_pipeline.py --steps setup data phase1
python run_atag_pipeline.py --steps evaluate generate
python run_atag_pipeline.py --skip-training  # Use existing models
```

## 🏗️ Model Architecture

### 1. Visual Feature Extraction
- **Backbone**: DenseNet-121 pretrained on ImageNet
- **Features**: Global + spatial feature maps (7×7)
- **Attention**: Spatial attention mechanism
- **Output**: Visual features + abnormality/attribute predictions

### 2. ATAG Construction  
- **Input**: Radiology report text
- **Processing**: NLP-based entity extraction
- **Graph**: Nodes (abnormalities, attributes) + Edges (relationships)
- **Encoding**: PyTorch Geometric Data format

### 3. Graph Encoding
- **Architecture**: Graph Attention Network (GAT)
- **Layers**: 3 layers with 8 attention heads
- **Pooling**: Hierarchical (mean + max pooling)
- **Output**: Graph-level embeddings

### 4. Report Generation
- **Architecture**: Hierarchical LSTM (sentence + word level)
- **Attention**: Visual + graph attention mechanisms
- **Fusion**: HAT + GATE mechanisms
- **Output**: Generated radiology reports

## 📊 Training Strategy

### Phase 1: Encoder Training (50 epochs)
- **Objective**: Abnormality/attribute classification
- **Loss**: Weighted Binary Cross-Entropy
- **Optimization**: AdamW with cosine annealing
- **Metrics**: F1-score, AUC, Average Precision

### Phase 2: Decoder Training (100 epochs)  
- **Objective**: Report generation
- **Loss**: Cross-entropy with label smoothing
- **Encoders**: Frozen from Phase 1
- **Metrics**: BLEU, ROUGE, CIDEr, Clinical F1

### Multi-task Learning
- **Visual encoder**: Image → abnormalities + attributes
- **Graph encoder**: ATAG → abnormalities + attributes  
- **Decoder**: Features → medical reports
- **Joint optimization**: Weighted loss combination

## 📈 Evaluation Metrics

### Generation Quality
- **BLEU-1/4**: N-gram precision
- **ROUGE-L**: Longest common subsequence
- **CIDEr**: Consensus-based evaluation
- **METEOR**: Alignment-based scoring

### Clinical Accuracy
- **CE-F1**: Clinical entity F1-score
- **RadRQI-F1**: Radiology report quality
- **Abnormality F1**: Disease detection accuracy
- **Attribute F1**: Modifier prediction accuracy

### Diversity Metrics
- **Distinct-1/2**: Vocabulary diversity
- **Entropy**: Report variability
- **Coverage**: Concept coverage

## 🎨 Visualization Features

### ATAG Visualization
- **Static plots**: NetworkX + Matplotlib
- **Interactive**: Plotly with hover details
- **Node coloring**: By abnormality/attribute type
- **Edge styling**: By relationship type

### Attention Maps
- **Visual attention**: Spatial attention over image regions
- **Graph attention**: Attention over graph nodes
- **Temporal**: Attention evolution during generation
- **Heatmaps**: Attention weight visualization

### Training Curves
- **Loss curves**: Training vs validation
- **Metrics**: F1, BLEU, ROUGE over epochs
- **Learning rate**: Scheduler visualization
- **Convergence**: Early stopping analysis

## 🔬 Extensions & Future Work

### Model Improvements
- **Graph Transformer**: Replace GAT with Transformer
- **R-GCN**: Relational Graph Convolutional Networks
- **Graph Diffusion**: Uncertainty modeling
- **Multi-scale**: Multi-resolution visual processing

### Training Enhancements  
- **Contrastive Learning**: Visual-text alignment
- **Reinforcement Learning**: SCST fine-tuning
- **Curriculum Learning**: Progressive difficulty
- **Meta-learning**: Few-shot adaptation

### Clinical Applications
- **Multi-modal**: CT, MRI integration
- **Temporal**: Longitudinal report comparison
- **Uncertainty**: Confidence estimation
- **Explanation**: Interpretable predictions

## 🐛 Troubleshooting

### Common Issues

**CUDA Out of Memory**
```bash
# Reduce batch size in configs/training_config.yaml
batch_size: 8  # Instead of 16
```

**Dataset Not Found**
```bash
# Check data directory structure
ls data/chest-xrays-indiana-university/
# Should contain: images/, ecgen-radiology/
```

**Import Errors**
```bash
# Reinstall dependencies
pip install -r requirements.txt --force-reinstall
python -m spacy download en_core_web_sm
```

**Training Convergence Issues**
```bash
# Adjust learning rate in configs/training_config.yaml
learning_rate: 5e-5  # Instead of 1e-4
```

### Performance Optimization
- **Mixed Precision**: Enabled by default for GPU training
- **Gradient Clipping**: Prevents exploding gradients
- **DataLoader**: Multi-worker data loading
- **Checkpointing**: Regular model saving

## 📚 References

1. "Attributed Abnormality Graph Learning for Radiology Report Generation"
2. "Graph Attention Networks" (Veličković et al.)
3. "DenseNet: Densely Connected Convolutional Networks"
4. "Show, Attend and Tell: Neural Image Caption Generation with Visual Attention"

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🤝 Contributing

1. Fork the repository
2. Create feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open Pull Request

## 📧 Contact

For questions and support, please open an issue or contact the maintainers.

---

**Note**: This implementation is for research and educational purposes. For clinical applications, please ensure proper validation and regulatory compliance.

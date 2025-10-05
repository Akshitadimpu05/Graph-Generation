"""
Setup script for ATAG-based X-ray Report Generation project.
Downloads dataset, sets up environment, and prepares for training.
"""

import os
import sys
import subprocess
import argparse
import zipfile
import requests
from tqdm import tqdm
import yaml


def download_file(url: str, filename: str):
    """Download file with progress bar."""
    response = requests.get(url, stream=True)
    total_size = int(response.headers.get('content-length', 0))
    
    with open(filename, 'wb') as f, tqdm(
        desc=filename,
        total=total_size,
        unit='iB',
        unit_scale=True,
        unit_divisor=1024,
    ) as pbar:
        for chunk in response.iter_content(chunk_size=8192):
            size = f.write(chunk)
            pbar.update(size)


def setup_environment():
    """Set up Python environment and install dependencies."""
    print("Setting up Python environment...")
    
    # Create virtual environment
    if not os.path.exists('atag_env'):
        print("Creating virtual environment...")
        subprocess.run([sys.executable, '-m', 'venv', 'atag_env'], check=True)
        print("Virtual environment created: atag_env")
    else:
        print("Virtual environment already exists: atag_env")
    
    # Install dependencies
    print("Installing dependencies...")
    
    # Determine pip path
    if os.name == 'nt':  # Windows
        pip_path = os.path.join('atag_env', 'Scripts', 'pip')
        python_path = os.path.join('atag_env', 'Scripts', 'python')
    else:  # Unix/Linux/macOS
        pip_path = os.path.join('atag_env', 'bin', 'pip')
        python_path = os.path.join('atag_env', 'bin', 'python')
    
    # Upgrade pip
    subprocess.run([python_path, '-m', 'pip', 'install', '--upgrade', 'pip'], check=True)
    
    # Install requirements
    subprocess.run([pip_path, 'install', '-r', 'requirements.txt'], check=True)
    
    # Install spaCy model
    subprocess.run([python_path, '-m', 'spacy', 'download', 'en_core_web_sm'], check=True)
    
    print("Dependencies installed successfully!")


def download_dataset():
    """Download and extract IU X-Ray dataset."""
    print("Setting up dataset...")
    
    data_dir = "data"
    os.makedirs(data_dir, exist_ok=True)
    
    # Note: The actual IU X-Ray dataset requires registration and manual download
    # This is a placeholder for the setup process
    
    dataset_path = os.path.join(data_dir, "chest-xrays-indiana-university")
    
    if not os.path.exists(dataset_path):
        print("\n" + "="*60)
        print("DATASET DOWNLOAD INSTRUCTIONS")
        print("="*60)
        print("The IU X-Ray dataset requires manual download due to licensing.")
        print("Please follow these steps:")
        print()
        print("1. Visit: https://www.kaggle.com/datasets/raddar/chest-xrays-indiana-university")
        print("2. Download the dataset zip file")
        print("3. Extract it to: data/chest-xrays-indiana-university/")
        print()
        print("Alternative: Use Kaggle API")
        print("1. Install kaggle: pip install kaggle")
        print("2. Setup API credentials: https://github.com/Kaggle/kaggle-api")
        print("3. Run: kaggle datasets download -d raddar/chest-xrays-indiana-university")
        print("4. Extract to data/ directory")
        print()
        print("For now, creating dummy data structure for testing...")
        
        # Create dummy data structure
        os.makedirs(dataset_path, exist_ok=True)
        os.makedirs(os.path.join(dataset_path, "images"), exist_ok=True)
        os.makedirs(os.path.join(dataset_path, "ecgen-radiology"), exist_ok=True)
        
        # Create dummy XML report
        dummy_xml = """<?xml version="1.0" encoding="UTF-8"?>
<eCitation>
    <uid>dummy_001</uid>
    <AbstractText Label="FINDINGS">
        There is pneumonia in the left lower lobe with moderate severity. No pleural effusion is seen.
    </AbstractText>
    <AbstractText Label="IMPRESSION">
        Left lower lobe pneumonia.
    </AbstractText>
    <parentImage id="dummy_001"/>
</eCitation>"""
        
        with open(os.path.join(dataset_path, "ecgen-radiology", "dummy_001.xml"), 'w') as f:
            f.write(dummy_xml)
        
        print("Dummy data structure created for testing.")
    else:
        print("Dataset directory already exists.")


def setup_directories():
    """Create necessary directories."""
    directories = [
        "data",
        "checkpoints", 
        "outputs",
        "outputs/generated_reports",
        "outputs/visualizations",
        "notebooks",
        "logs"
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"Created directory: {directory}")


def create_sample_notebook():
    """Create a sample Jupyter notebook for exploration."""
    notebook_content = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# ATAG-based X-ray Report Generation\n",
                    "\n",
                    "This notebook demonstrates the ATAG (Attributed Abnormality Graph) approach for generating radiology reports from chest X-ray images.\n",
                    "\n",
                    "## Overview\n",
                    "\n",
                    "The system consists of three main components:\n",
                    "1. **Visual Encoder**: DenseNet-121 for extracting visual features\n",
                    "2. **Graph Encoder**: Graph Attention Network for learning ATAG representations\n",
                    "3. **Decoder**: Hierarchical LSTM for generating reports\n"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import sys\n",
                    "import os\n",
                    "sys.path.append('..')\n",
                    "\n",
                    "import torch\n",
                    "import yaml\n",
                    "import matplotlib.pyplot as plt\n",
                    "import numpy as np\n",
                    "\n",
                    "from src.models.atag_model import create_atag_model\n",
                    "from src.data.dataset import create_data_loaders\n",
                    "from src.visualization.graph_viz import create_atag_visualizer\n",
                    "from src.data.atag_utils import create_dummy_atag\n",
                    "\n",
                    "print(\"Imports successful!\")"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## Load Configuration"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# Load model configuration\n",
                    "with open('../configs/model_config.yaml', 'r') as f:\n",
                    "    config = yaml.safe_load(f)\n",
                    "\n",
                    "print(\"Configuration loaded:\")\n",
                    "print(f\"Visual Encoder: {config['visual_encoder']['backbone']}\")\n",
                    "print(f\"Graph Encoder: {config['graph_encoder']['model_type']}\")\n",
                    "print(f\"Decoder: {config['decoder']['type']}\")"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## Create and Visualize ATAG"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# Create a dummy ATAG for demonstration\n",
                    "atag_data = create_dummy_atag(config)\n",
                    "\n",
                    "print(f\"ATAG created with {atag_data.x.size(0)} nodes and {atag_data.edge_index.size(1)} edges\")\n",
                    "\n",
                    "# Visualize ATAG\n",
                    "visualizer = create_atag_visualizer(config)\n",
                    "fig = visualizer.visualize_atag_static(atag_data, title=\"Sample ATAG\")\n",
                    "plt.show()"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## Model Architecture"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# Create model (dummy vocabulary for demonstration)\n",
                    "vocab = {'<PAD>': 0, '<SOS>': 1, '<EOS>': 2, '<UNK>': 3}\n",
                    "vocab_size = len(vocab)\n",
                    "\n",
                    "model = create_atag_model(config, vocab_size, vocab)\n",
                    "\n",
                    "# Print model information\n",
                    "total_params = sum(p.numel() for p in model.parameters())\n",
                    "print(f\"Total parameters: {total_params:,}\")\n",
                    "\n",
                    "# Print model architecture\n",
                    "print(\"\\nModel Architecture:\")\n",
                    "print(model)"
                ]
            }
        ],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python", 
                "name": "python3"
            },
            "language_info": {
                "name": "python",
                "version": "3.8.0"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 4
    }
    
    import json
    notebook_path = "notebooks/atag_exploration.ipynb"
    with open(notebook_path, 'w') as f:
        json.dump(notebook_content, f, indent=2)
    
    print(f"Sample notebook created: {notebook_path}")


def print_usage_instructions():
    """Print usage instructions."""
    print("\n" + "="*60)
    print("SETUP COMPLETE!")
    print("="*60)
    print()
    print("Next steps:")
    print()
    print("1. Activate virtual environment:")
    if os.name == 'nt':
        print("   atag_env\\Scripts\\activate")
    else:
        print("   source atag_env/bin/activate")
    print()
    print("2. Download the IU X-Ray dataset (see instructions above)")
    print()
    print("3. Train the model:")
    print("   # Phase 1: Train encoders")
    print("   python src/training/train_phase1.py --config configs/training_config.yaml")
    print()
    print("   # Phase 2: Train decoder")
    print("   python src/training/train_phase2.py --config configs/training_config.yaml \\")
    print("          --phase1_checkpoint checkpoints/best_model.pth")
    print()
    print("4. Generate reports:")
    print("   python src/generate_reports.py --model_path checkpoints/best_model.pth \\")
    print("                                  --image_path path/to/xray.jpg")
    print()
    print("5. Evaluate model:")
    print("   python src/evaluation/evaluate.py --model_path checkpoints/best_model.pth")
    print()
    print("6. Explore with Jupyter:")
    print("   jupyter notebook notebooks/atag_exploration.ipynb")
    print()
    print("For more details, see README.md")


def main():
    """Main setup function."""
    parser = argparse.ArgumentParser(description='Setup ATAG X-ray Report Generation project')
    parser.add_argument('--skip-env', action='store_true', 
                       help='Skip virtual environment setup')
    parser.add_argument('--skip-dataset', action='store_true',
                       help='Skip dataset download')
    parser.add_argument('--skip-notebook', action='store_true',
                       help='Skip notebook creation')
    
    args = parser.parse_args()
    
    print("Setting up ATAG-based X-ray Report Generation project...")
    
    # Setup directories
    setup_directories()
    
    # Setup environment
    if not args.skip_env:
        setup_environment()
    else:
        print("Skipping environment setup...")
    
    # Download dataset
    if not args.skip_dataset:
        download_dataset()
    else:
        print("Skipping dataset download...")
    
    # Create sample notebook
    if not args.skip_notebook:
        create_sample_notebook()
    else:
        print("Skipping notebook creation...")
    
    # Print usage instructions
    print_usage_instructions()


if __name__ == "__main__":
    main()

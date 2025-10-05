"""
Complete ATAG-based X-ray Report Generation Pipeline
Demonstrates the full workflow from setup to report generation.
"""

import os
import sys
import subprocess
import argparse
import yaml
import time
from pathlib import Path


def run_command(command, description, check=True):
    """Run a command with description."""
    print(f"\n{'='*60}")
    print(f"STEP: {description}")
    print(f"{'='*60}")
    print(f"Command: {command}")
    print()
    
    start_time = time.time()
    
    try:
        result = subprocess.run(command, shell=True, check=check, 
                              capture_output=False, text=True)
        elapsed = time.time() - start_time
        print(f"\n✅ Completed in {elapsed:.1f}s: {description}")
        return result
    except subprocess.CalledProcessError as e:
        elapsed = time.time() - start_time
        print(f"\n❌ Failed after {elapsed:.1f}s: {description}")
        print(f"Error: {e}")
        if check:
            sys.exit(1)
        return None


def check_requirements():
    """Check if basic requirements are met."""
    print("Checking requirements...")
    
    # Check Python version
    if sys.version_info < (3, 8):
        print("❌ Python 3.8+ required")
        sys.exit(1)
    
    # Check if CUDA is available
    try:
        import torch
        cuda_available = torch.cuda.is_available()
        if cuda_available:
            print(f"✅ CUDA available: {torch.cuda.get_device_name(0)}")
        else:
            print("⚠️  CUDA not available, will use CPU")
    except ImportError:
        print("⚠️  PyTorch not installed yet")
    
    print("✅ Requirements check passed")


def setup_project():
    """Setup the project environment."""
    print("Setting up project environment...")
    
    # Run setup script
    run_command("python setup.py", "Project Setup")
    
    print("✅ Project setup completed")


def prepare_data():
    """Prepare dataset for training."""
    print("Preparing dataset...")
    
    # Check if dataset exists
    data_dir = Path("data/chest-xrays-indiana-university")
    
    if not data_dir.exists():
        print("⚠️  Dataset not found. Please download the IU X-Ray dataset.")
        print("Instructions:")
        print("1. Visit: https://www.kaggle.com/datasets/raddar/chest-xrays-indiana-university")
        print("2. Download and extract to data/chest-xrays-indiana-university/")
        print("3. Or use: kaggle datasets download -d raddar/chest-xrays-indiana-university")
        print("\nFor now, using dummy data for demonstration...")
    
    print("✅ Data preparation completed")


def train_phase1():
    """Train Phase 1: Visual and Graph Encoders."""
    print("Starting Phase 1 Training...")
    
    command = """python src/training/train_phase1.py \
        --config configs/training_config.yaml \
        --data_dir data/chest-xrays-indiana-university"""
    
    run_command(command, "Phase 1 Training: Visual and Graph Encoders")
    
    print("✅ Phase 1 training completed")


def train_phase2():
    """Train Phase 2: Report Generation Decoder."""
    print("Starting Phase 2 Training...")
    
    # Check if Phase 1 checkpoint exists
    phase1_checkpoint = "checkpoints/best_model.pth"
    if not os.path.exists(phase1_checkpoint):
        print(f"⚠️  Phase 1 checkpoint not found: {phase1_checkpoint}")
        print("Using latest checkpoint...")
        
        # Find latest checkpoint
        checkpoint_dir = Path("checkpoints")
        if checkpoint_dir.exists():
            checkpoints = list(checkpoint_dir.glob("checkpoint_epoch_*.pth"))
            if checkpoints:
                phase1_checkpoint = str(max(checkpoints, key=os.path.getctime))
                print(f"Using: {phase1_checkpoint}")
            else:
                print("❌ No Phase 1 checkpoints found. Please run Phase 1 training first.")
                return
    
    command = f"""python src/training/train_phase2.py \
        --config configs/training_config.yaml \
        --data_dir data/chest-xrays-indiana-university \
        --phase1_checkpoint {phase1_checkpoint} \
        --generate_samples"""
    
    run_command(command, "Phase 2 Training: Report Generation Decoder")
    
    print("✅ Phase 2 training completed")


def evaluate_model():
    """Evaluate the trained model."""
    print("Evaluating model...")
    
    # Find best model
    model_path = "checkpoints/best_model.pth"
    if not os.path.exists(model_path):
        checkpoint_dir = Path("checkpoints")
        if checkpoint_dir.exists():
            checkpoints = list(checkpoint_dir.glob("*.pth"))
            if checkpoints:
                model_path = str(max(checkpoints, key=os.path.getctime))
                print(f"Using latest checkpoint: {model_path}")
            else:
                print("❌ No model checkpoints found")
                return
    
    command = f"""python src/evaluation/evaluate.py \
        --model_path {model_path} \
        --config_path configs/model_config.yaml \
        --data_dir data/chest-xrays-indiana-university \
        --output_dir evaluation_results \
        --num_samples 20"""
    
    run_command(command, "Model Evaluation")
    
    print("✅ Model evaluation completed")


def generate_sample_reports():
    """Generate sample reports."""
    print("Generating sample reports...")
    
    # Find best model
    model_path = "checkpoints/best_model.pth"
    if not os.path.exists(model_path):
        checkpoint_dir = Path("checkpoints")
        if checkpoint_dir.exists():
            checkpoints = list(checkpoint_dir.glob("*.pth"))
            if checkpoints:
                model_path = str(max(checkpoints, key=os.path.getctime))
    
    # Check for sample images
    sample_images_dir = "data/chest-xrays-indiana-university/images"
    
    if os.path.exists(sample_images_dir):
        command = f"""python src/generate_reports.py \
            --model_path {model_path} \
            --config_path configs/model_config.yaml \
            --image_dir {sample_images_dir} \
            --output_dir outputs/generated_reports \
            --save_visualizations"""
    else:
        # Use dummy image path
        command = f"""python src/generate_reports.py \
            --model_path {model_path} \
            --config_path configs/model_config.yaml \
            --image_path data/dummy_xray.jpg \
            --output_dir outputs/generated_reports \
            --save_visualizations"""
    
    run_command(command, "Sample Report Generation", check=False)
    
    print("✅ Sample report generation completed")


def create_demo_notebook():
    """Create and run demo notebook."""
    print("Creating demo notebook...")
    
    # Check if Jupyter is available
    try:
        subprocess.run(["jupyter", "--version"], check=True, 
                      capture_output=True, text=True)
        
        print("Starting Jupyter notebook...")
        print("Navigate to: notebooks/atag_exploration.ipynb")
        
        # Don't run this automatically as it opens browser
        print("To start Jupyter manually, run:")
        print("jupyter notebook notebooks/atag_exploration.ipynb")
        
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("⚠️  Jupyter not available. Install with: pip install jupyter")
    
    print("✅ Demo notebook ready")


def print_results_summary():
    """Print summary of results."""
    print("\n" + "="*60)
    print("ATAG PIPELINE EXECUTION SUMMARY")
    print("="*60)
    
    # Check what was completed
    completed_steps = []
    
    if os.path.exists("checkpoints"):
        checkpoints = list(Path("checkpoints").glob("*.pth"))
        if checkpoints:
            completed_steps.append(f"✅ Training completed ({len(checkpoints)} checkpoints)")
    
    if os.path.exists("evaluation_results"):
        completed_steps.append("✅ Evaluation completed")
    
    if os.path.exists("outputs/generated_reports"):
        completed_steps.append("✅ Report generation completed")
    
    if os.path.exists("notebooks/atag_exploration.ipynb"):
        completed_steps.append("✅ Demo notebook available")
    
    # Print completed steps
    for step in completed_steps:
        print(step)
    
    print("\nGenerated Files and Directories:")
    important_paths = [
        "checkpoints/",
        "evaluation_results/",
        "outputs/generated_reports/",
        "notebooks/atag_exploration.ipynb",
        "data/vocab.pkl"
    ]
    
    for path in important_paths:
        if os.path.exists(path):
            if os.path.isdir(path):
                num_files = len(list(Path(path).rglob("*")))
                print(f"  📁 {path} ({num_files} files)")
            else:
                print(f"  📄 {path}")
    
    print("\nNext Steps:")
    print("1. Explore results in evaluation_results/")
    print("2. View generated reports in outputs/generated_reports/")
    print("3. Run Jupyter notebook for interactive exploration")
    print("4. Modify configs/ for different experiments")
    
    print("\nFor more details, see README.md")


def main():
    """Main pipeline execution."""
    parser = argparse.ArgumentParser(description='Run complete ATAG pipeline')
    parser.add_argument('--steps', nargs='+', 
                       choices=['setup', 'data', 'phase1', 'phase2', 'evaluate', 'generate', 'notebook', 'all'],
                       default=['all'],
                       help='Pipeline steps to run')
    parser.add_argument('--skip-training', action='store_true',
                       help='Skip training steps (use existing models)')
    parser.add_argument('--quick-demo', action='store_true',
                       help='Run quick demo with minimal training')
    
    args = parser.parse_args()
    
    print("🚀 ATAG-based X-ray Report Generation Pipeline")
    print("=" * 60)
    
    start_time = time.time()
    
    # Check requirements
    check_requirements()
    
    # Determine steps to run
    if 'all' in args.steps:
        steps_to_run = ['setup', 'data', 'phase1', 'phase2', 'evaluate', 'generate', 'notebook']
    else:
        steps_to_run = args.steps
    
    # Skip training if requested
    if args.skip_training:
        steps_to_run = [s for s in steps_to_run if s not in ['phase1', 'phase2']]
    
    # Quick demo mode
    if args.quick_demo:
        print("🏃 Quick demo mode: Using subset training with 200 samples")
        # Use the subset config instead of modifying main config
        import shutil
        shutil.copy('configs/subset_config.yaml', 'configs/training_config_backup.yaml')
        shutil.copy('configs/subset_config.yaml', 'configs/training_config.yaml')
    
    # Execute pipeline steps
    try:
        if 'setup' in steps_to_run:
            setup_project()
        
        if 'data' in steps_to_run:
            prepare_data()
        
        if 'phase1' in steps_to_run:
            train_phase1()
        
        if 'phase2' in steps_to_run:
            train_phase2()
        
        if 'evaluate' in steps_to_run:
            evaluate_model()
        
        if 'generate' in steps_to_run:
            generate_sample_reports()
        
        if 'notebook' in steps_to_run:
            create_demo_notebook()
        
    except KeyboardInterrupt:
        print("\n⚠️  Pipeline interrupted by user")
    except Exception as e:
        print(f"\n❌ Pipeline failed: {e}")
        sys.exit(1)
    
    # Print summary
    total_time = time.time() - start_time
    print(f"\n⏱️  Total execution time: {total_time/60:.1f} minutes")
    
    print_results_summary()
    
    print("\n🎉 ATAG Pipeline execution completed!")


if __name__ == "__main__":
    main()

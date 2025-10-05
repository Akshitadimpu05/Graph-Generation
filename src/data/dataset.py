"""
Dataset loader for IU X-Ray (OpenI) dataset with ATAG construction.
Supports loading images, reports, and constructing attributed abnormality graphs.
"""

import os
import json
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import xml.etree.ElementTree as ET
from typing import Dict, List, Tuple, Optional, Any
import numpy as np
from collections import defaultdict, Counter
import pickle
import re

from .atag_utils import ATAGConstructor
from .preprocessing import ReportPreprocessor, ImagePreprocessor


class IUXRayDataset(Dataset):
    """
    IU X-Ray dataset loader with ATAG construction.
    
    Features:
    - Loads chest X-ray images and radiology reports
    - Supports data augmentation and preprocessing
    - Handles multi-view images (frontal/lateral)
    """
    
    def create_data_loaders(data_dir: str, config: Dict[str, Any]) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create train, validation, and test data loaders.
        # Load or create vocabulary
        self.vocab = self._load_or_create_vocab()
        
        print(f"Loaded {len(self.samples)} samples for {split} split")
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """Get a single sample from the dataset."""
        sample = self.samples[idx]
        
        try:
            # Load and preprocess image
            image = self._load_image(sample['image_path'])
            if self.transform:
                image = self.transform(image)
            
            # Load and preprocess report
            report_text = sample['report']
            processed_report = self.report_preprocessor.preprocess_report(report_text)
            
            # Tokenize report
            tokens = self.report_preprocessor.tokenize_report(processed_report, self.vocab)
            
            # Construct ATAG
            visual_features = torch.randn(self.config['visual_encoder']['feature_dim'])  # Placeholder
            atag_data = self.atag_constructor.construct_atag_from_report(
                processed_report, visual_features
            )
            
            # Create target labels for abnormalities and attributes
            abnormality_labels = self._create_abnormality_labels(processed_report)
            attribute_labels = self._create_attribute_labels(processed_report)
            
            return {
                'image': image,
                'report_text': processed_report,
                'report_tokens': torch.tensor(tokens, dtype=torch.long),
                'atag_data': atag_data,
                'abnormality_labels': torch.tensor(abnormality_labels, dtype=torch.float),
                'attribute_labels': torch.tensor(attribute_labels, dtype=torch.float),
                'sample_id': sample['id'],
                'image_path': sample['image_path']
            }
            
        except Exception as e:
            print(f"Error loading sample {idx}: {e}")
            # Return a dummy sample in case of error
            return self._get_dummy_sample()
    
    def _load_metadata(self) -> pd.DataFrame:
        """Load dataset metadata from XML files."""
        # IU X-Ray dataset structure
        reports_dir = os.path.join(self.data_dir, "ecgen-radiology")
        images_dir = os.path.join(self.data_dir, "images")
        
        # Parse XML reports
        reports_data = []
        
        if os.path.exists(reports_dir):
            for filename in os.listdir(reports_dir):
                if filename.endswith('.xml'):
                    xml_path = os.path.join(reports_dir, filename)
                    report_data = self._parse_xml_report(xml_path)
                    if report_data:
                        reports_data.append(report_data)
        
        # Convert to DataFrame
        if reports_data:
            metadata = pd.DataFrame(reports_data)
        else:
            # Create dummy metadata for testing
            metadata = self._create_dummy_metadata()
        
        return metadata
    
    def _parse_xml_report(self, xml_path: str) -> Optional[Dict[str, Any]]:
        """Parse XML report file."""
        try:
            tree = ET.parse(xml_path)
            root = tree.getroot()
            
            # Extract report information
            report_data = {
                'id': root.find('.//uid').text if root.find('.//uid') is not None else os.path.basename(xml_path),
                'findings': '',
                'impression': '',
                'images': []
            }
            
            # Extract findings and impression
            findings_elem = root.find('.//AbstractText[@Label="FINDINGS"]')
            if findings_elem is not None and findings_elem.text:
                report_data['findings'] = findings_elem.text.strip()
            
            impression_elem = root.find('.//AbstractText[@Label="IMPRESSION"]')
            if impression_elem is not None and impression_elem.text:
                report_data['impression'] = impression_elem.text.strip()
            
            # Extract associated images
            for img_elem in root.findall('.//parentImage'):
                if img_elem.get('id'):
                    report_data['images'].append(img_elem.get('id'))
            
            return report_data
            
        except Exception as e:
            print(f"Error parsing XML file {xml_path}: {e}")
            return None
    
    def _create_dummy_metadata(self) -> pd.DataFrame:
        """Create dummy metadata for testing when XML files are not available."""
        dummy_data = []
        
        # Create some dummy reports
        dummy_reports = [
            {
                'id': 'dummy_001',
                'findings': 'There is pneumonia in the left lower lobe with moderate severity. No pleural effusion.',
                'impression': 'Left lower lobe pneumonia.',
                'images': ['dummy_001.png']
            },
            {
                'id': 'dummy_002', 
                'findings': 'Bilateral pleural effusions are present. Cardiomegaly is noted.',
                'impression': 'Bilateral pleural effusions and cardiomegaly.',
                'images': ['dummy_002.png']
            },
            {
                'id': 'dummy_003',
                'findings': 'No acute cardiopulmonary abnormality. Lungs are clear.',
                'impression': 'Normal chest X-ray.',
                'images': ['dummy_003.png']
            }
        ]
        
        return pd.DataFrame(dummy_reports)
    
    def _prepare_samples(self) -> List[Dict[str, Any]]:
        """Prepare samples for the specified split."""
        samples = []
        
        for _, row in self.metadata.iterrows():
            # Combine findings and impression
            report = f"{row['findings']} {row['impression']}".strip()
            
            # Handle multiple images per report
            for image_id in row['images']:
                # Look for actual image file
                image_path = self._find_image_path(image_id)
                
                if image_path or self.split == "train":  # Allow dummy images for training
                    samples.append({
                        'id': f"{row['id']}_{image_id}",
                        'report': report,
                        'image_path': image_path,
                        'image_id': image_id
                    })
        
        # Split data
        np.random.seed(42)
        np.random.shuffle(samples)
        
        train_size = int(0.8 * len(samples))
        val_size = int(0.1 * len(samples))
        
        if self.split == "train":
            return samples[:train_size]
        elif self.split == "val":
            return samples[train_size:train_size + val_size]
        else:  # test
            return samples[train_size + val_size:]
    
    def _find_image_path(self, image_id: str) -> Optional[str]:
        """Find the actual path to an image file."""
        images_dir = os.path.join(self.data_dir, "images")
        
        # Common image extensions
        extensions = ['.png', '.jpg', '.jpeg', '.dcm']
        
        for ext in extensions:
            image_path = os.path.join(images_dir, f"{image_id}{ext}")
            if os.path.exists(image_path):
                return image_path
        
        # If not found, return None (will use dummy image)
        return None
    
    def _load_image(self, image_path: Optional[str]) -> Image.Image:
        """Load and preprocess image."""
        if image_path and os.path.exists(image_path):
            try:
                image = Image.open(image_path).convert('RGB')
                return image
            except Exception as e:
                print(f"Error loading image {image_path}: {e}")
        
        # Create dummy image if file not found
        return self._create_dummy_image()
    
    def _create_dummy_image(self) -> Image.Image:
        """Create a dummy chest X-ray image for testing."""
        # Create a simple gradient image that resembles a chest X-ray
        size = (512, 512)
        image_array = np.zeros((*size, 3), dtype=np.uint8)
        
        # Create a simple chest-like pattern
        center_x, center_y = size[0] // 2, size[1] // 2
        for i in range(size[0]):
            for j in range(size[1]):
                # Distance from center
                dist = np.sqrt((i - center_x) ** 2 + (j - center_y) ** 2)
                # Create a radial gradient
                intensity = max(0, 255 - int(dist * 0.5))
                image_array[i, j] = [intensity, intensity, intensity]
        
        return Image.fromarray(image_array)
    
    def _load_or_create_vocab(self) -> Dict[str, int]:
        """Load existing vocabulary or create new one."""
        vocab_path = os.path.join(self.data_dir, "vocab.pkl")
        
        if os.path.exists(vocab_path) and self.split != "train":
            with open(vocab_path, 'rb') as f:
                return pickle.load(f)
        
        # Create vocabulary from training data
        vocab = self._create_vocabulary()
        
        # Save vocabulary
        os.makedirs(os.path.dirname(vocab_path), exist_ok=True)
        with open(vocab_path, 'wb') as f:
            pickle.dump(vocab, f)
        
        return vocab
    
    def _create_vocabulary(self) -> Dict[str, int]:
        """Create vocabulary from all reports."""
        word_counts = Counter()
        
        # Collect all words from reports
        for sample in self.samples:
            processed_report = self.report_preprocessor.preprocess_report(sample['report'])
            words = processed_report.lower().split()
            word_counts.update(words)
        
        # Create vocabulary with special tokens
        vocab = {
            '<PAD>': 0,
            '<SOS>': 1,
            '<EOS>': 2,
            '<UNK>': 3
        }
        
        # Add most frequent words
        min_freq = 2
        for word, count in word_counts.most_common():
            if count >= min_freq and len(vocab) < self.config['decoder']['lstm']['vocab_size']:
                vocab[word] = len(vocab)
        
        print(f"Created vocabulary with {len(vocab)} words")
        return vocab
    
    def _create_abnormality_labels(self, report_text: str) -> List[float]:
        """Create binary labels for abnormalities."""
        labels = [0.0] * len(self.config['atag']['abnormalities'])
        
        report_lower = report_text.lower()
        for i, abnormality in enumerate(self.config['atag']['abnormalities']):
            abnorm_pattern = abnormality.replace('_', ' ')
            if abnorm_pattern in report_lower:
                labels[i] = 1.0
        
        return labels
    
    def _create_attribute_labels(self, report_text: str) -> List[float]:
        """Create binary labels for attributes."""
        num_attributes = sum(len(attrs) for attrs in self.config['atag']['attributes'].values())
        labels = [0.0] * num_attributes
        
        report_lower = report_text.lower()
        idx = 0
        
        for attr_type, attr_values in self.config['atag']['attributes'].items():
            for attr_value in attr_values:
                attr_pattern = attr_value.replace('_', ' ')
                if attr_pattern in report_lower:
                    labels[idx] = 1.0
                idx += 1
        
        return labels
    
    def _get_dummy_sample(self) -> Dict[str, Any]:
        """Return a dummy sample in case of errors."""
        dummy_image = self._create_dummy_image()
        if self.transform:
            dummy_image = self.transform(dummy_image)
        
        dummy_tokens = [1, 2]  # <SOS>, <EOS>
        visual_features = torch.randn(self.config['visual_encoder']['feature_dim'])
        dummy_atag = self.atag_constructor.construct_atag_from_report("Normal chest.", visual_features)
        
        return {
            'image': dummy_image,
            'report_text': "Normal chest X-ray.",
            'report_tokens': torch.tensor(dummy_tokens, dtype=torch.long),
            'atag_data': dummy_atag,
            'abnormality_labels': torch.zeros(len(self.config['atag']['abnormalities'])),
            'attribute_labels': torch.zeros(sum(len(attrs) for attrs in self.config['atag']['attributes'].values())),
            'sample_id': 'dummy',
            'image_path': 'dummy.png'
        }


def collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Custom collate function for batching ATAG data."""
    from torch_geometric.data import Batch
    
    # Separate different data types
    images = torch.stack([item['image'] for item in batch])
    report_texts = [item['report_text'] for item in batch]
    sample_ids = [item['sample_id'] for item in batch]
    image_paths = [item['image_path'] for item in batch]
    
    # Pad report tokens
    report_tokens = [item['report_tokens'] for item in batch]
    max_len = max(len(tokens) for tokens in report_tokens)
    padded_tokens = torch.zeros(len(batch), max_len, dtype=torch.long)
    
    for i, tokens in enumerate(report_tokens):
        padded_tokens[i, :len(tokens)] = tokens
    
    # Batch ATAG data
    atag_batch = Batch.from_data_list([item['atag_data'] for item in batch])
    
    # Stack labels
    abnormality_labels = torch.stack([item['abnormality_labels'] for item in batch])
    attribute_labels = torch.stack([item['attribute_labels'] for item in batch])
    
    return {
        'images': images,
        'report_texts': report_texts,
        'report_tokens': padded_tokens,
        'atag_data': atag_batch,
        'abnormality_labels': abnormality_labels,
        'attribute_labels': attribute_labels,
        'sample_ids': sample_ids,
        'image_paths': image_paths
    }


def create_data_loaders(data_dir: str, config: Dict) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Create data loaders for train, validation, and test sets."""
    
    # Define transforms
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(0.5),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Create datasets
    train_dataset = IUXRayDataset(data_dir, config, split="train", transform=train_transform)
    val_dataset = IUXRayDataset(data_dir, config, split="val", transform=val_test_transform)
    test_dataset = IUXRayDataset(data_dir, config, split="test", transform=val_test_transform)
    
    # Handle subset training
    if config['data'].get('subset_mode', False) and config['data'].get('max_samples'):
        max_samples = config['data']['max_samples']
        
        # Calculate subset sizes proportionally
        total_samples = len(train_dataset) + len(val_dataset) + len(test_dataset)
        train_subset_size = min(int(max_samples * 0.8), len(train_dataset))
        val_subset_size = min(int(max_samples * 0.1), len(val_dataset))
        test_subset_size = min(int(max_samples * 0.1), len(test_dataset))
        
        print(f"🔄 Subset mode: Using {train_subset_size + val_subset_size + test_subset_size} samples out of {total_samples}")
        print(f"   Train: {train_subset_size}, Val: {val_subset_size}, Test: {test_subset_size}")
        
        # Create subset indices
        if config['data']['shuffle']:
            torch.manual_seed(config['training']['seed'])
            train_indices = torch.randperm(len(train_dataset))[:train_subset_size].tolist()
            val_indices = torch.randperm(len(val_dataset))[:val_subset_size].tolist()
            test_indices = torch.randperm(len(test_dataset))[:test_subset_size].tolist()
        else:
            train_indices = list(range(train_subset_size))
            val_indices = list(range(val_subset_size))
            test_indices = list(range(test_subset_size))
        
        # Create subsets
        from torch.utils.data import Subset
        train_dataset = Subset(train_dataset, train_indices)
        val_dataset = Subset(val_dataset, val_indices)
        test_dataset = Subset(test_dataset, test_indices)
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['training']['phase1']['batch_size'],
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=4,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['training']['phase1']['batch_size'],
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=4,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=config['training']['phase1']['batch_size'],
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=4,
        pin_memory=True
    )
    
    return train_loader, val_loader, test_loader

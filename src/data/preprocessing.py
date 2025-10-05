"""
Data preprocessing utilities for radiology reports and medical images.
Includes text cleaning, tokenization, and image preprocessing.
"""

import re
import string
import torch
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from PIL import Image
import cv2
from collections import Counter
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.stem import WordNetLemmatizer
import spacy


class ReportPreprocessor:
    """Preprocessor for radiology reports."""
    
    def __init__(self, config: Dict):
        self.config = config
        
        # Download required NLTK data
        try:
            nltk.data.find('tokenizers/punkt')
        except LookupError:
            nltk.download('punkt')
        
        try:
            nltk.data.find('corpora/stopwords')
        except LookupError:
            nltk.download('stopwords')
            
        try:
            nltk.data.find('corpora/wordnet')
        except LookupError:
            nltk.download('wordnet')
        
        # Initialize NLP tools
        self.stop_words = set(stopwords.words('english'))
        self.lemmatizer = WordNetLemmatizer()
        
        # Medical-specific preprocessing patterns
        self.medical_abbreviations = {
            'pa': 'posteroanterior',
            'ap': 'anteroposterior', 
            'lat': 'lateral',
            'cxr': 'chest x-ray',
            'ct': 'computed tomography',
            'mri': 'magnetic resonance imaging',
            'copd': 'chronic obstructive pulmonary disease',
            'chf': 'congestive heart failure',
            'pe': 'pulmonary embolism',
            'dvt': 'deep vein thrombosis',
            'mi': 'myocardial infarction',
            'cabg': 'coronary artery bypass graft',
            'ptx': 'pneumothorax',
            'sob': 'shortness of breath',
            'doe': 'dyspnea on exertion',
            'nkda': 'no known drug allergies',
            'nkfa': 'no known food allergies'
        }
        
        # Common radiology section headers to remove/standardize
        self.section_headers = [
            'findings:', 'impression:', 'conclusion:', 'recommendation:',
            'clinical history:', 'indication:', 'technique:', 'comparison:',
            'report:', 'study:', 'exam:', 'procedure:'
        ]
        
    def preprocess_report(self, report_text: str) -> str:
        """
        Comprehensive preprocessing of radiology reports.
        
        Args:
            report_text: Raw radiology report text
            
        Returns:
            Preprocessed and cleaned report text
        """
        if not report_text or not isinstance(report_text, str):
            return ""
        
        # Convert to lowercase
        text = report_text.lower()
        
        # Remove section headers
        text = self._remove_section_headers(text)
        
        # Expand medical abbreviations
        text = self._expand_abbreviations(text)
        
        # Clean and normalize text
        text = self._clean_text(text)
        
        # Remove redundant phrases
        text = self._remove_redundant_phrases(text)
        
        # Normalize medical terminology
        text = self._normalize_medical_terms(text)
        
        return text.strip()
    
    def _remove_section_headers(self, text: str) -> str:
        """Remove common radiology section headers."""
        for header in self.section_headers:
            # Remove header at the beginning of lines
            pattern = rf'^\s*{re.escape(header)}\s*'
            text = re.sub(pattern, '', text, flags=re.MULTILINE | re.IGNORECASE)
            
            # Remove header in the middle of text
            pattern = rf'\s+{re.escape(header)}\s+'
            text = re.sub(pattern, ' ', text, flags=re.IGNORECASE)
        
        return text
    
    def _expand_abbreviations(self, text: str) -> str:
        """Expand medical abbreviations."""
        words = text.split()
        expanded_words = []
        
        for word in words:
            # Remove punctuation for matching
            clean_word = word.strip(string.punctuation).lower()
            
            if clean_word in self.medical_abbreviations:
                # Replace with expansion, preserving punctuation
                expansion = self.medical_abbreviations[clean_word]
                if word != clean_word:
                    # Preserve punctuation
                    punctuation = ''.join(c for c in word if c in string.punctuation)
                    expanded_words.append(expansion + punctuation)
                else:
                    expanded_words.append(expansion)
            else:
                expanded_words.append(word)
        
        return ' '.join(expanded_words)
    
    def _clean_text(self, text: str) -> str:
        """Clean and normalize text."""
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove special characters but keep medical-relevant punctuation
        text = re.sub(r'[^\w\s\.\,\;\:\-\(\)]', '', text)
        
        # Normalize numbers and measurements
        text = self._normalize_measurements(text)
        
        # Remove very short words (likely artifacts)
        words = text.split()
        words = [word for word in words if len(word) > 1 or word in ['a', 'i']]
        
        return ' '.join(words)
    
    def _normalize_measurements(self, text: str) -> str:
        """Normalize medical measurements and numbers."""
        # Normalize common measurements
        text = re.sub(r'(\d+)\s*cm', r'\1 centimeters', text)
        text = re.sub(r'(\d+)\s*mm', r'\1 millimeters', text)
        text = re.sub(r'(\d+)\s*kg', r'\1 kilograms', text)
        text = re.sub(r'(\d+)\s*lbs?', r'\1 pounds', text)
        
        # Normalize percentages
        text = re.sub(r'(\d+)\s*%', r'\1 percent', text)
        
        # Normalize ranges
        text = re.sub(r'(\d+)\s*-\s*(\d+)', r'\1 to \2', text)
        
        return text
    
    def _remove_redundant_phrases(self, text: str) -> str:
        """Remove redundant and non-informative phrases."""
        redundant_phrases = [
            'the patient',
            'there is no',
            'there are no',
            'no evidence of',
            'no signs of',
            'no indication of',
            'appears to be',
            'consistent with',
            'compatible with',
            'suggestive of'
        ]
        
        for phrase in redundant_phrases:
            text = re.sub(rf'\b{re.escape(phrase)}\b', '', text, flags=re.IGNORECASE)
        
        # Clean up extra spaces
        text = re.sub(r'\s+', ' ', text)
        
        return text
    
    def _normalize_medical_terms(self, text: str) -> str:
        """Normalize medical terminology for consistency."""
        # Normalize anatomical terms
        anatomical_normalizations = {
            'bilateral': 'bilateral',
            'bilaterally': 'bilateral',
            'unilateral': 'unilateral',
            'unilaterally': 'unilateral',
            'left sided': 'left',
            'right sided': 'right',
            'upper lobe': 'upper_lobe',
            'middle lobe': 'middle_lobe', 
            'lower lobe': 'lower_lobe',
            'lung fields': 'lungs',
            'pulmonary': 'lung',
            'cardiac': 'heart',
            'cardiopulmonary': 'heart_lung'
        }
        
        for original, normalized in anatomical_normalizations.items():
            text = re.sub(rf'\b{re.escape(original)}\b', normalized, text, flags=re.IGNORECASE)
        
        return text
    
    def tokenize_report(self, report_text: str, vocab: Dict[str, int]) -> List[int]:
        """
        Tokenize report text using vocabulary.
        
        Args:
            report_text: Preprocessed report text
            vocab: Vocabulary dictionary
            
        Returns:
            List of token IDs
        """
        # Add special tokens
        tokens = ['<SOS>']
        
        # Tokenize text
        words = word_tokenize(report_text.lower())
        
        # Convert words to token IDs
        for word in words:
            if word in vocab:
                tokens.append(word)
            else:
                tokens.append('<UNK>')
        
        # Add end token
        tokens.append('<EOS>')
        
        # Convert to IDs
        token_ids = [vocab.get(token, vocab['<UNK>']) for token in tokens]
        
        return token_ids
    
    def extract_clinical_entities(self, report_text: str) -> Dict[str, List[str]]:
        """
        Extract clinical entities from report text.
        
        Args:
            report_text: Report text
            
        Returns:
            Dictionary of extracted entities by category
        """
        entities = {
            'abnormalities': [],
            'anatomical_locations': [],
            'severity_modifiers': [],
            'negation_contexts': []
        }
        
        # Define patterns for different entity types
        abnormality_patterns = [
            r'\b(pneumonia|pneumothorax|pleural effusion|atelectasis|cardiomegaly)\b',
            r'\b(consolidation|edema|emphysema|fibrosis|mass|nodule|infiltration)\b'
        ]
        
        location_patterns = [
            r'\b(left|right|bilateral|upper|middle|lower|lobe|lung|cardiac|mediastinal)\b'
        ]
        
        severity_patterns = [
            r'\b(mild|moderate|severe|minimal|extensive|large|small)\b'
        ]
        
        negation_patterns = [
            r'\b(no|not|without|absent|clear|normal|negative)\b'
        ]
        
        # Extract entities using patterns
        for pattern in abnormality_patterns:
            matches = re.findall(pattern, report_text.lower())
            entities['abnormalities'].extend(matches)
        
        for pattern in location_patterns:
            matches = re.findall(pattern, report_text.lower())
            entities['anatomical_locations'].extend(matches)
        
        for pattern in severity_patterns:
            matches = re.findall(pattern, report_text.lower())
            entities['severity_modifiers'].extend(matches)
        
        for pattern in negation_patterns:
            matches = re.findall(pattern, report_text.lower())
            entities['negation_contexts'].extend(matches)
        
        # Remove duplicates
        for key in entities:
            entities[key] = list(set(entities[key]))
        
        return entities


class ImagePreprocessor:
    """Preprocessor for medical images."""
    
    def __init__(self, config: Dict):
        self.config = config
        self.target_size = tuple(config['data']['image_size'])
        
    def preprocess_image(self, image: Image.Image) -> np.ndarray:
        """
        Preprocess medical image.
        
        Args:
            image: PIL Image
            
        Returns:
            Preprocessed image array
        """
        # Convert to numpy array
        img_array = np.array(image)
        
        # Convert to grayscale if needed
        if len(img_array.shape) == 3 and img_array.shape[2] == 3:
            img_array = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        
        # Resize image
        img_array = cv2.resize(img_array, self.target_size)
        
        # Normalize intensity
        img_array = self._normalize_intensity(img_array)
        
        # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
        img_array = self._apply_clahe(img_array)
        
        # Convert back to RGB for pretrained models
        if len(img_array.shape) == 2:
            img_array = np.stack([img_array] * 3, axis=-1)
        
        return img_array
    
    def _normalize_intensity(self, image: np.ndarray) -> np.ndarray:
        """Normalize image intensity to [0, 255] range."""
        # Handle different bit depths
        if image.dtype == np.uint16:
            # Convert 16-bit to 8-bit
            image = (image / 256).astype(np.uint8)
        elif image.dtype == np.float32 or image.dtype == np.float64:
            # Convert float to uint8
            image = (image * 255).astype(np.uint8)
        
        # Normalize to full range
        min_val, max_val = image.min(), image.max()
        if max_val > min_val:
            image = ((image - min_val) / (max_val - min_val) * 255).astype(np.uint8)
        
        return image
    
    def _apply_clahe(self, image: np.ndarray) -> np.ndarray:
        """Apply Contrast Limited Adaptive Histogram Equalization."""
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        
        if len(image.shape) == 2:
            return clahe.apply(image)
        else:
            # Apply to each channel
            channels = []
            for i in range(image.shape[2]):
                channels.append(clahe.apply(image[:, :, i]))
            return np.stack(channels, axis=2)
    
    def augment_image(self, image: np.ndarray, augmentation_params: Dict) -> np.ndarray:
        """
        Apply data augmentation to image.
        
        Args:
            image: Input image array
            augmentation_params: Augmentation parameters
            
        Returns:
            Augmented image
        """
        # Random horizontal flip
        if np.random.random() < augmentation_params.get('horizontal_flip', 0.0):
            image = cv2.flip(image, 1)
        
        # Random rotation
        rotation_angle = augmentation_params.get('rotation', 0)
        if rotation_angle > 0:
            angle = np.random.uniform(-rotation_angle, rotation_angle)
            center = (image.shape[1] // 2, image.shape[0] // 2)
            rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
            image = cv2.warpAffine(image, rotation_matrix, (image.shape[1], image.shape[0]))
        
        # Random brightness and contrast
        brightness = augmentation_params.get('brightness', 0.0)
        contrast = augmentation_params.get('contrast', 0.0)
        
        if brightness > 0 or contrast > 0:
            alpha = 1.0 + np.random.uniform(-contrast, contrast)  # Contrast
            beta = np.random.uniform(-brightness, brightness) * 255  # Brightness
            image = cv2.convertScaleAbs(image, alpha=alpha, beta=beta)
        
        return image


class MedicalTextNormalizer:
    """Advanced medical text normalization using medical ontologies."""
    
    def __init__(self):
        # Medical concept mappings (simplified - in practice, use UMLS or similar)
        self.concept_mappings = {
            'findings': {
                'infiltrate': 'infiltration',
                'opacity': 'opacity',
                'consolidation': 'consolidation',
                'atelectasis': 'atelectasis',
                'pneumothorax': 'pneumothorax',
                'pleural effusion': 'pleural_effusion',
                'cardiomegaly': 'cardiomegaly',
                'pneumonia': 'pneumonia'
            },
            'locations': {
                'right upper lobe': 'right_upper_lobe',
                'right middle lobe': 'right_middle_lobe', 
                'right lower lobe': 'right_lower_lobe',
                'left upper lobe': 'left_upper_lobe',
                'left lower lobe': 'left_lower_lobe',
                'bilateral': 'bilateral',
                'mediastinum': 'mediastinal',
                'cardiac silhouette': 'cardiac'
            },
            'severity': {
                'mild': 'mild',
                'moderate': 'moderate',
                'severe': 'severe',
                'minimal': 'mild',
                'extensive': 'severe',
                'large': 'severe',
                'small': 'mild'
            }
        }
    
    def normalize_medical_concepts(self, text: str) -> str:
        """Normalize medical concepts in text."""
        normalized_text = text
        
        for category, mappings in self.concept_mappings.items():
            for original, normalized in mappings.items():
                pattern = rf'\b{re.escape(original)}\b'
                normalized_text = re.sub(pattern, normalized, normalized_text, flags=re.IGNORECASE)
        
        return normalized_text
    
    def extract_negation_context(self, text: str) -> Dict[str, bool]:
        """Extract negation context for medical findings."""
        # Simple negation detection (can be enhanced with NegEx or similar)
        negation_patterns = [
            r'\bno\s+(?:evidence\s+of\s+)?(\w+)',
            r'\bwithout\s+(\w+)',
            r'\babsent\s+(\w+)',
            r'\bnegative\s+for\s+(\w+)',
            r'\bdenies\s+(\w+)'
        ]
        
        negated_concepts = {}
        
        for pattern in negation_patterns:
            matches = re.finditer(pattern, text.lower())
            for match in matches:
                concept = match.group(1)
                negated_concepts[concept] = True
        
        return negated_concepts


def create_preprocessing_pipeline(config: Dict) -> Tuple[ReportPreprocessor, ImagePreprocessor]:
    """Create preprocessing pipeline."""
    report_processor = ReportPreprocessor(config)
    image_processor = ImagePreprocessor(config)
    
    return report_processor, image_processor

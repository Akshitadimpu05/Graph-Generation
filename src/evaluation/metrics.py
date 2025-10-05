"""
Evaluation metrics for ATAG-based X-ray report generation.
Includes classification metrics (F1, AUC) and generation metrics (BLEU, ROUGE, CIDEr).
"""

import numpy as np
import torch
from typing import Dict, List, Tuple, Any, Optional
from sklearn.metrics import (
    f1_score, precision_score, recall_score, roc_auc_score, 
    average_precision_score, accuracy_score, classification_report
)
from collections import Counter
import re
import nltk
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer
import math


def compute_classification_metrics(predictions: np.ndarray, targets: np.ndarray,
                                 threshold: float = 0.5) -> Dict[str, float]:
    """
    Compute classification metrics for abnormality/attribute prediction.
    
    Args:
        predictions: Predicted probabilities [batch_size, num_classes]
        targets: Ground truth binary labels [batch_size, num_classes]
        threshold: Classification threshold
        
    Returns:
        Dictionary of classification metrics
    """
    # Convert predictions to binary
    pred_binary = (predictions >= threshold).astype(int)
    
    # Compute metrics
    metrics = {}
    
    # Micro-averaged metrics
    metrics['micro_f1'] = f1_score(targets, pred_binary, average='micro', zero_division=0)
    metrics['micro_precision'] = precision_score(targets, pred_binary, average='micro', zero_division=0)
    metrics['micro_recall'] = recall_score(targets, pred_binary, average='micro', zero_division=0)
    
    # Macro-averaged metrics
    metrics['macro_f1'] = f1_score(targets, pred_binary, average='macro', zero_division=0)
    metrics['macro_precision'] = precision_score(targets, pred_binary, average='macro', zero_division=0)
    metrics['macro_recall'] = recall_score(targets, pred_binary, average='macro', zero_division=0)
    
    # Weighted metrics
    metrics['weighted_f1'] = f1_score(targets, pred_binary, average='weighted', zero_division=0)
    
    # Overall accuracy
    metrics['accuracy'] = accuracy_score(targets, pred_binary)
    
    # AUC metrics (if predictions are probabilities)
    try:
        metrics['micro_auc'] = roc_auc_score(targets, predictions, average='micro')
        metrics['macro_auc'] = roc_auc_score(targets, predictions, average='macro')
        metrics['weighted_auc'] = roc_auc_score(targets, predictions, average='weighted')
    except ValueError:
        # Handle case where all targets are 0 or 1
        metrics['micro_auc'] = 0.0
        metrics['macro_auc'] = 0.0
        metrics['weighted_auc'] = 0.0
    
    # Average precision
    try:
        metrics['micro_ap'] = average_precision_score(targets, predictions, average='micro')
        metrics['macro_ap'] = average_precision_score(targets, predictions, average='macro')
    except ValueError:
        metrics['micro_ap'] = 0.0
        metrics['macro_ap'] = 0.0
    
    # Per-class F1 scores (return mean for simplicity)
    per_class_f1 = f1_score(targets, pred_binary, average=None, zero_division=0)
    metrics['mean_per_class_f1'] = np.mean(per_class_f1)
    
    return metrics


def compute_generation_metrics(generated_reports: List[str], 
                             reference_reports: List[str]) -> Dict[str, float]:
    """
    Compute text generation metrics for radiology reports.
    
    Args:
        generated_reports: List of generated report texts
        reference_reports: List of reference report texts
        
    Returns:
        Dictionary of generation metrics
    """
    metrics = {}
    
    # Ensure we have the same number of generated and reference reports
    min_len = min(len(generated_reports), len(reference_reports))
    generated_reports = generated_reports[:min_len]
    reference_reports = reference_reports[:min_len]
    
    if min_len == 0:
        return {
            'bleu1': 0.0, 'bleu2': 0.0, 'bleu3': 0.0, 'bleu4': 0.0,
            'rouge_1': 0.0, 'rouge_2': 0.0, 'rouge_l': 0.0,
            'cider': 0.0, 'meteor': 0.0
        }
    
    # BLEU scores
    bleu_scores = compute_bleu_scores(generated_reports, reference_reports)
    metrics.update(bleu_scores)
    
    # ROUGE scores
    rouge_scores = compute_rouge_scores(generated_reports, reference_reports)
    metrics.update(rouge_scores)
    
    # CIDEr score
    cider_score = compute_cider_score(generated_reports, reference_reports)
    metrics['cider'] = cider_score
    
    # METEOR score (simplified version)
    meteor_score = compute_meteor_score(generated_reports, reference_reports)
    metrics['meteor'] = meteor_score
    
    return metrics


def compute_bleu_scores(generated_reports: List[str], 
                       reference_reports: List[str]) -> Dict[str, float]:
    """Compute BLEU scores."""
    smoothing = SmoothingFunction().method1
    
    bleu1_scores = []
    bleu2_scores = []
    bleu3_scores = []
    bleu4_scores = []
    
    for gen_report, ref_report in zip(generated_reports, reference_reports):
        # Tokenize
        gen_tokens = gen_report.lower().split()
        ref_tokens = [ref_report.lower().split()]  # List of reference token lists
        
        # Compute BLEU scores
        try:
            bleu1 = sentence_bleu(ref_tokens, gen_tokens, weights=(1, 0, 0, 0), smoothing_function=smoothing)
            bleu2 = sentence_bleu(ref_tokens, gen_tokens, weights=(0.5, 0.5, 0, 0), smoothing_function=smoothing)
            bleu3 = sentence_bleu(ref_tokens, gen_tokens, weights=(0.33, 0.33, 0.33, 0), smoothing_function=smoothing)
            bleu4 = sentence_bleu(ref_tokens, gen_tokens, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smoothing)
            
            bleu1_scores.append(bleu1)
            bleu2_scores.append(bleu2)
            bleu3_scores.append(bleu3)
            bleu4_scores.append(bleu4)
        except:
            # Handle edge cases
            bleu1_scores.append(0.0)
            bleu2_scores.append(0.0)
            bleu3_scores.append(0.0)
            bleu4_scores.append(0.0)
    
    return {
        'bleu1': np.mean(bleu1_scores),
        'bleu2': np.mean(bleu2_scores),
        'bleu3': np.mean(bleu3_scores),
        'bleu4': np.mean(bleu4_scores)
    }


def compute_rouge_scores(generated_reports: List[str], 
                        reference_reports: List[str]) -> Dict[str, float]:
    """Compute ROUGE scores."""
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    
    rouge1_scores = []
    rouge2_scores = []
    rougeL_scores = []
    
    for gen_report, ref_report in zip(generated_reports, reference_reports):
        scores = scorer.score(ref_report, gen_report)
        
        rouge1_scores.append(scores['rouge1'].fmeasure)
        rouge2_scores.append(scores['rouge2'].fmeasure)
        rougeL_scores.append(scores['rougeL'].fmeasure)
    
    return {
        'rouge_1': np.mean(rouge1_scores),
        'rouge_2': np.mean(rouge2_scores),
        'rouge_l': np.mean(rougeL_scores)
    }


def compute_cider_score(generated_reports: List[str], 
                       reference_reports: List[str]) -> float:
    """
    Compute CIDEr score (simplified implementation).
    CIDEr measures consensus between generated and reference sentences.
    """
    def get_ngrams(tokens: List[str], n: int) -> Counter:
        """Get n-grams from tokens."""
        ngrams = []
        for i in range(len(tokens) - n + 1):
            ngrams.append(' '.join(tokens[i:i+n]))
        return Counter(ngrams)
    
    def compute_tf_idf(ngram_counts: List[Counter], ngram: str) -> List[float]:
        """Compute TF-IDF scores for n-gram."""
        # Term frequency
        tf_scores = []
        for counts in ngram_counts:
            tf = counts[ngram] / max(sum(counts.values()), 1)
            tf_scores.append(tf)
        
        # Document frequency
        df = sum(1 for counts in ngram_counts if ngram in counts)
        idf = math.log(len(ngram_counts) / max(df, 1))
        
        # TF-IDF
        tfidf_scores = [tf * idf for tf in tf_scores]
        return tfidf_scores
    
    # Tokenize all reports
    gen_tokens_list = [report.lower().split() for report in generated_reports]
    ref_tokens_list = [report.lower().split() for report in reference_reports]
    
    cider_scores = []
    
    for gen_tokens, ref_tokens in zip(gen_tokens_list, ref_tokens_list):
        score = 0.0
        
        # Compute for n-grams 1 to 4
        for n in range(1, 5):
            gen_ngrams = get_ngrams(gen_tokens, n)
            ref_ngrams = get_ngrams(ref_tokens, n)
            
            # Get all unique n-grams
            all_ngrams = set(gen_ngrams.keys()) | set(ref_ngrams.keys())
            
            if not all_ngrams:
                continue
            
            # Compute cosine similarity
            dot_product = 0.0
            gen_norm = 0.0
            ref_norm = 0.0
            
            for ngram in all_ngrams:
                gen_count = gen_ngrams.get(ngram, 0)
                ref_count = ref_ngrams.get(ngram, 0)
                
                dot_product += gen_count * ref_count
                gen_norm += gen_count ** 2
                ref_norm += ref_count ** 2
            
            if gen_norm > 0 and ref_norm > 0:
                similarity = dot_product / (math.sqrt(gen_norm) * math.sqrt(ref_norm))
                score += similarity
        
        cider_scores.append(score / 4.0)  # Average over n-grams
    
    return np.mean(cider_scores)


def compute_meteor_score(generated_reports: List[str], 
                        reference_reports: List[str]) -> float:
    """
    Compute METEOR score (simplified implementation).
    METEOR considers precision, recall, and word order.
    """
    def get_matches(gen_tokens: List[str], ref_tokens: List[str]) -> Tuple[int, int, int]:
        """Get exact matches between generated and reference tokens."""
        gen_set = set(gen_tokens)
        ref_set = set(ref_tokens)
        
        matches = len(gen_set & ref_set)
        gen_len = len(gen_tokens)
        ref_len = len(ref_tokens)
        
        return matches, gen_len, ref_len
    
    meteor_scores = []
    
    for gen_report, ref_report in zip(generated_reports, reference_reports):
        gen_tokens = gen_report.lower().split()
        ref_tokens = ref_report.lower().split()
        
        matches, gen_len, ref_len = get_matches(gen_tokens, ref_tokens)
        
        if gen_len == 0 or ref_len == 0:
            meteor_scores.append(0.0)
            continue
        
        # Precision and recall
        precision = matches / gen_len if gen_len > 0 else 0
        recall = matches / ref_len if ref_len > 0 else 0
        
        # F-score
        if precision + recall > 0:
            f_score = (10 * precision * recall) / (recall + 9 * precision)
        else:
            f_score = 0.0
        
        meteor_scores.append(f_score)
    
    return np.mean(meteor_scores)


def compute_clinical_metrics(generated_reports: List[str], 
                           reference_reports: List[str],
                           abnormalities: List[str]) -> Dict[str, float]:
    """
    Compute clinical evaluation metrics specific to radiology reports.
    
    Args:
        generated_reports: Generated reports
        reference_reports: Reference reports
        abnormalities: List of abnormalities to check
        
    Returns:
        Clinical evaluation metrics
    """
    def extract_abnormalities(report: str, abnormalities: List[str]) -> set:
        """Extract mentioned abnormalities from report."""
        report_lower = report.lower()
        found = set()
        
        for abnorm in abnormalities:
            abnorm_pattern = abnorm.replace('_', ' ')
            if abnorm_pattern in report_lower:
                found.add(abnorm)
        
        return found
    
    # Extract abnormalities from all reports
    gen_abnormalities = [extract_abnormalities(report, abnormalities) for report in generated_reports]
    ref_abnormalities = [extract_abnormalities(report, abnormalities) for report in reference_reports]
    
    # Compute clinical metrics
    precision_scores = []
    recall_scores = []
    f1_scores = []
    
    for gen_abnorms, ref_abnorms in zip(gen_abnormalities, ref_abnormalities):
        if len(gen_abnorms) == 0 and len(ref_abnorms) == 0:
            precision_scores.append(1.0)
            recall_scores.append(1.0)
            f1_scores.append(1.0)
        elif len(gen_abnorms) == 0:
            precision_scores.append(0.0)
            recall_scores.append(0.0)
            f1_scores.append(0.0)
        elif len(ref_abnorms) == 0:
            precision_scores.append(0.0)
            recall_scores.append(0.0)
            f1_scores.append(0.0)
        else:
            intersection = gen_abnorms & ref_abnorms
            
            precision = len(intersection) / len(gen_abnorms)
            recall = len(intersection) / len(ref_abnorms)
            
            if precision + recall > 0:
                f1 = 2 * precision * recall / (precision + recall)
            else:
                f1 = 0.0
            
            precision_scores.append(precision)
            recall_scores.append(recall)
            f1_scores.append(f1)
    
    return {
        'clinical_precision': np.mean(precision_scores),
        'clinical_recall': np.mean(recall_scores),
        'clinical_f1': np.mean(f1_scores)
    }


def compute_diversity_metrics(generated_reports: List[str]) -> Dict[str, float]:
    """
    Compute diversity metrics for generated reports.
    
    Args:
        generated_reports: List of generated reports
        
    Returns:
        Diversity metrics
    """
    if not generated_reports:
        return {'distinct_1': 0.0, 'distinct_2': 0.0, 'entropy': 0.0}
    
    # Tokenize all reports
    all_tokens = []
    all_bigrams = []
    
    for report in generated_reports:
        tokens = report.lower().split()
        all_tokens.extend(tokens)
        
        # Generate bigrams
        for i in range(len(tokens) - 1):
            all_bigrams.append((tokens[i], tokens[i+1]))
    
    # Distinct-1: ratio of unique unigrams to total unigrams
    distinct_1 = len(set(all_tokens)) / max(len(all_tokens), 1)
    
    # Distinct-2: ratio of unique bigrams to total bigrams
    distinct_2 = len(set(all_bigrams)) / max(len(all_bigrams), 1)
    
    # Entropy
    token_counts = Counter(all_tokens)
    total_tokens = len(all_tokens)
    
    entropy = 0.0
    for count in token_counts.values():
        prob = count / total_tokens
        entropy -= prob * math.log2(prob)
    
    return {
        'distinct_1': distinct_1,
        'distinct_2': distinct_2,
        'entropy': entropy
    }


class MetricsComputer:
    """Utility class for computing all metrics."""
    
    def __init__(self, abnormalities: List[str]):
        self.abnormalities = abnormalities
    
    def compute_all_metrics(self, 
                          generated_reports: List[str],
                          reference_reports: List[str],
                          abnormality_predictions: Optional[np.ndarray] = None,
                          abnormality_targets: Optional[np.ndarray] = None,
                          attribute_predictions: Optional[np.ndarray] = None,
                          attribute_targets: Optional[np.ndarray] = None) -> Dict[str, float]:
        """Compute all evaluation metrics."""
        metrics = {}
        
        # Generation metrics
        generation_metrics = compute_generation_metrics(generated_reports, reference_reports)
        metrics.update(generation_metrics)
        
        # Clinical metrics
        clinical_metrics = compute_clinical_metrics(
            generated_reports, reference_reports, self.abnormalities
        )
        metrics.update(clinical_metrics)
        
        # Diversity metrics
        diversity_metrics = compute_diversity_metrics(generated_reports)
        metrics.update(diversity_metrics)
        
        # Classification metrics
        if abnormality_predictions is not None and abnormality_targets is not None:
            abnorm_metrics = compute_classification_metrics(
                abnormality_predictions, abnormality_targets
            )
            metrics.update({f"abnormality_{k}": v for k, v in abnorm_metrics.items()})
        
        if attribute_predictions is not None and attribute_targets is not None:
            attr_metrics = compute_classification_metrics(
                attribute_predictions, attribute_targets
            )
            metrics.update({f"attribute_{k}": v for k, v in attr_metrics.items()})
        
        return metrics

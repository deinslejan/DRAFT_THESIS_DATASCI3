"""
Core logic for sequence alignment, clustering, and averaging.
Includes K-Means, DTW Barycentric Averaging (DBA), and DTW classification.
"""
import pickle
from fastdtw import fastdtw
from scipy.spatial.distance import euclidean
from tqdm import tqdm
from sklearn.metrics import precision_score, recall_score, f1_score
import json
import numpy as np
from sklearn.cluster import KMeans
from tslearn.barycenters import dtw_barycenter_averaging
import config  # We'll get constants like DBA_MAX_ITERATIONS from here
from tqdm import tqdm
from sklearn.metrics import precision_score, recall_score, f1_score
import json
from src.data_processing import VALID_SUBJECTS, VALID_VERBS

def _extract_train_features(features_dict, dataset, gloss):
    """(Private) Extract all training features for a specific gloss."""
    if gloss not in dataset or 'train' not in dataset[gloss]:
        return []
    
    train_features = []
    for video_info in dataset[gloss]['train']:
        video_id = video_info['video_id']
        # Check if features were successfully extracted for this video
        if gloss in features_dict and video_id in features_dict[gloss]:
            train_features.append(features_dict[gloss][video_id])
    
    return train_features

def _cluster_features(features_list, num_clusters):
    """(Private) Cluster feature sequences using k-means on their mean."""
    if len(features_list) < num_clusters:
        # Not enough samples to cluster, just return labels
        return np.arange(len(features_list))
    
    # Flatten features for k-means by taking the mean across time
    # This gives a single vector (D,) for each sequence (T, D)
    flattened = np.array([np.mean(feat, axis=0) for feat in features_list])
    
    kmeans = KMeans(
        n_clusters=num_clusters, 
        random_state=config.RANDOM_SEED, 
        n_init=10
    )
    cluster_labels = kmeans.fit_predict(flattened)
    
    return cluster_labels

def _create_template_from_cluster(features_subset):
    """(Private) Create a template from a subset of features using DBA."""
    if not features_subset:
        return None
    if len(features_subset) == 1:
        return features_subset[0] # Return the only sample
    
    # Use DBA to create an average template
    template = dtw_barycenter_averaging(
        features_subset,
        max_iter=config.DBA_MAX_ITERATIONS,
        verbose=False
    )
    
    return template

def create_multi_templates(features_dict, dataset):
    """
    Creates multiple templates per class using K-Means clustering and DBA.
    
    Args:
        features_dict (dict): Pre-extracted I3D features.
        dataset (dict): Dataset with train/val/test splits.
    
    Returns:
        dict: {gloss: [template1, template2, ...]}
    """
    print("\n" + "="*80)
    print(f"CREATING MULTI-TEMPLATES (k={config.NUM_TEMPLATES_PER_CLASS} per class)")
    print("="*80)
    
    multi_templates = {}
    
    for gloss in features_dict.keys():
        # 1. Get all training features for this gloss
        train_features = _extract_train_features(features_dict, dataset, gloss)
        
        if not train_features:
            print(f"  SKIP {gloss}: No training features")
            continue
        
        # 2. Cluster the features into k groups
        cluster_labels = _cluster_features(
            train_features, 
            num_clusters=config.NUM_TEMPLATES_PER_CLASS
        )
        
        # 3. Create one template for each cluster using DBA
        templates = []
        for cluster_id in range(config.NUM_TEMPLATES_PER_CLASS):
            # Get all features belonging to this cluster
            cluster_mask = (cluster_labels == cluster_id)
            cluster_feats = [train_features[i] for i in range(len(train_features)) if cluster_mask[i]]
            
            if cluster_feats:
                template = _create_template_from_cluster(cluster_feats)
                if template is not None:
                    templates.append(template)
        
        multi_templates[gloss] = templates
        print(f"  {gloss}: {len(train_features)} train samples -> {len(templates)} templates")
    
    print("\n" + "="*80)
    print(f"CREATED MULTI-TEMPLATES FOR {len(multi_templates)} CLASSES")
    print("="*80)
    
    return multi_templates

class WordDTWClassifier:
    """Word-level DTW classifier with multi-template support"""
    
    def __init__(self, templates_path):
        """Load templates (single or multi)"""
        print(f"Loading templates from: {templates_path}")
        with open(templates_path, 'rb') as f:
            self.templates = pickle.load(f)
        
        # Detect multi-template mode
        first_gloss = list(self.templates.keys())[0]
        if isinstance(self.templates[first_gloss], list):
            total_templates = sum(len(t) for t in self.templates.values())
            print(f"Multi-template mode: {len(self.templates)} classes, {total_templates} total templates")
            self.multi_template_mode = True
        else:
            print(f"Single template mode: {len(self.templates)} templates")
            self.multi_template_mode = False
    
    def classify(self, features, top_k=5, candidate_glosses=None):
        """
        Classify a video using DTW
        
        Returns:
            list of (gloss, distance) tuples sorted by distance
        """
        distances = []

        if candidate_glosses is None:
            candidate_glosses = self.templates.keys()
        
        for gloss in candidate_glosses:
            if gloss not in self.templates:
                continue
            template_data = self.templates[gloss]
            if self.multi_template_mode:
                # Multi-template: compute distance to all k templates and take minimum
                min_dist = float('inf')
                for template in template_data:
                    # --- IMPROVEMENT: Use radius from config ---
                    dist, _ = fastdtw(features, template, radius=config.SAKOE_CHIBA_RADIUS, dist=euclidean)
                    min_dist = min(min_dist, dist)
                distances.append((gloss, min_dist))
            else:
                # Single template
                dist, _ = fastdtw(features, template_data, radius=config.SAKOE_CHIBA_RADIUS, dist=euclidean)
                distances.append((gloss, dist))
        
        # Sort by distance (ascending)
        distances.sort(key=lambda x: x[1])
        return distances[:top_k]
    
    def evaluate(self, features_dict, dataset, split='test'):
        """
        Evaluate on a dataset split
        
        Returns:
            dict with accuracy metrics
        """
        print(f"\nEvaluating {split} split...")
        
        # Collect all test samples
        test_samples = []
        for gloss in features_dict.keys():
            if gloss not in dataset or split not in dataset[gloss]:
                continue
            for video_info in dataset[gloss][split]:
                video_id = video_info['video_id']
                if video_id in features_dict[gloss]:
                    test_samples.append({
                        'gloss': gloss,
                        'video_id': video_id,
                        'features': features_dict[gloss][video_id]
                    })
        
        if not test_samples:
            print(f"No samples found for split '{split}'. Skipping...")
            return None
            
        print(f"Total {split} samples: {len(test_samples)}")
        
        # Evaluate each sample
        correct = {k: 0 for k in config.TOP_K_VALUES}
        results = []
        
        # For precision/recall/F1 calculation
        true_labels = []
        pred_labels = []
        
        for sample in tqdm(test_samples, desc=f"{split.capitalize()} evaluation"):
            true_gloss = sample['gloss']
            features = sample['features']
            
            # Get top-k predictions
            top_k_max = max(config.TOP_K_VALUES)
            predictions = self.classify(features, top_k=top_k_max)
            pred_glosses = [p[0] for p in predictions]
            
            # Check top-k accuracy
            for k in config.TOP_K_VALUES:
                 if true_gloss in pred_glosses[:k]:
                    correct[k] += 1
            
            # Store labels for metrics
            true_labels.append(true_gloss)
            pred_labels.append(pred_glosses[0])
            
            results.append({
                'video_id': sample['video_id'],
                'true': true_gloss,
                'predicted': pred_glosses[0],
                f'top_{top_k_max}': pred_glosses,
                'distances': [p[1] for p in predictions],
                'correct': true_gloss == pred_glosses[0]
            })
        
        # Calculate accuracies
        total = len(test_samples)
        accuracies = {
            f'top_{k}': correct[k] / total * 100 for k in config.TOP_K_VALUES
        }
        
        # Calculate precision, recall, F1 (macro-averaged across all classes)
        all_labels = sorted(list(set(true_labels + pred_labels)))
        
        metrics = {
            'precision_macro': precision_score(true_labels, pred_labels, labels=all_labels, average='macro', zero_division=0),
            'recall_macro': recall_score(true_labels, pred_labels, labels=all_labels, average='macro', zero_division=0),
            'f1_macro': f1_score(true_labels, pred_labels, labels=all_labels, average='macro', zero_division=0),
            'precision_weighted': precision_score(true_labels, pred_labels, labels=all_labels, average='weighted', zero_division=0),
            'recall_weighted': recall_score(true_labels, pred_labels, labels=all_labels, average='weighted', zero_division=0),
            'f1_weighted': f1_score(true_labels, pred_labels, labels=all_labels, average='weighted', zero_division=0),
        }
        
        print(f"\n{split.upper()} RESULTS:")
        for k in config.TOP_K_VALUES:
            print(f"  Top-{k} Accuracy: {accuracies[f'top_{k}']:.2f}% ({correct[k]}/{total})")
        
        print(f"\n  Macro-averaged Metrics:")
        print(f"    Precision: {metrics['precision_macro']:.4f}")
        print(f"    Recall:    {metrics['recall_macro']:.4f}")
        print(f"    F1 Score:  {metrics['f1_macro']:.4f}")
        
        return {
            'split': split,
            'total_samples': total,
            'correct_counts': correct,
            'accuracies': accuracies,
            'metrics': metrics,
            'per_sample_results': results
        }

class SOVDTWClassifier:
    """
    DTW classifier for SOV sentences.
    Contains a WordDTWClassifier to classify segmented features.
    """
    
    def __init__(self, templates_path):
        """
        Initialize the classifier by loading a WordDTWClassifier.
        """
        # This class CONTAINS a word classifier
        self.word_classifier = WordDTWClassifier(templates_path)
        
        # Pre-calculate the list of object candidates
        self.object_candidates = [
            g for g in self.word_classifier.templates.keys() 
            if g not in VALID_SUBJECTS
        ]
        self.verb_candidates = VALID_VERBS
        self.subject_candidates = VALID_SUBJECTS

    def classify_sov_sample(self, sample, top_k=5):
        """
        Classify an SOV sample by segmenting and classifying each part.
        """
        features = sample['features']
        segment_info = sample['segment_info']
        
        # Extract segments
        subj_features = features[segment_info['subject']['start']:segment_info['subject']['end']]
        obj_features = features[segment_info['object']['start']:segment_info['object']['end']]
        verb_features = features[segment_info['verb']['start']:segment_info['verb']['end']]
        
        # Classify each segment
        # We use our enhanced WordDTWClassifier.classify method
        top_k_subj = self.word_classifier.classify(subj_features, top_k, self.subject_candidates)
        top_k_obj = self.word_classifier.classify(obj_features, top_k, self.object_candidates)
        top_k_verb = self.word_classifier.classify(verb_features, top_k, self.verb_candidates)
        
        # Extract top-1 predictions
        pred_subj, subj_dist = top_k_subj[0] if top_k_subj else (None, float('inf'))
        pred_obj, obj_dist = top_k_obj[0] if top_k_obj else (None, float('inf'))
        pred_verb, verb_dist = top_k_verb[0] if top_k_verb else (None, float('inf'))
        
        return {
            'predicted_subject': pred_subj,
            'predicted_object': pred_obj,
            'predicted_verb': pred_verb,
            'top_k_subjects': top_k_subj,
            'top_k_objects': top_k_obj,
            'top_k_verbs': top_k_verb,
            'subject_distance': float(subj_dist),
            'object_distance': float(obj_dist),
            'verb_distance': float(verb_dist),
            'ground_truth': sample['gloss_sequence']
        }

# -----------------------------------------------------------------
# SOV EVALUATION LOGIC
# -----------------------------------------------------------------

def evaluate_sov_dataset(classifier, sov_dataset, splits_to_eval=None):
    """
    Evaluate SOV dataset with DTW classification
    """
    if splits_to_eval is None:
        splits_to_eval = ['train', 'val', 'test']
    
    print("\n" + "="*80)
    print("EVALUATING SOV DTW CLASSIFICATION")
    print(f"Evaluating splits: {', '.join(splits_to_eval)}")
    print("="*80)
    
    results = {
        'metadata': sov_dataset['metadata'],
        'splits': {}
    }
    
    for split in splits_to_eval:
        print(f"\n{'='*80}\nEvaluating {split.upper()} split\n{'='*80}")
        
        split_results = {
            'predictions': [],
            'metrics': {},
            'total_samples': 0
        }
        
        # Counters
        correct_counts = {k: 0 for k in config.TOP_K_VALUES}
        correct_subj = 0
        correct_obj = 0
        correct_verb = 0
        correct_subj_topk = {k: 0 for k in config.TOP_K_VALUES}
        correct_obj_topk = {k: 0 for k in config.TOP_K_VALUES}
        correct_verb_topk = {k: 0 for k in config.TOP_K_VALUES}
        correct_all_topk = {k: 0 for k in config.TOP_K_VALUES}
        
        counts_partial = {0: 0, 1: 0, 2: 0, 3: 0} # 0/3, 1/3, 2/3, 3/3 correct
        total_penalty = 0.0
        
        total_dists = {'subj': 0.0, 'obj': 0.0, 'verb': 0.0}
        
        labels_true = {'subj': [], 'obj': [], 'verb': []}
        labels_pred = {'subj': [], 'obj': [], 'verb': []}
        
        # Get all samples for this split
        all_samples = []
        for combo_data in sov_dataset['combinations'].values():
            if split in combo_data:
                all_samples.extend(combo_data[split])
        
        if not all_samples:
            print(f"No samples found for split '{split}'. Skipping.")
            continue
            
        total_samples = len(all_samples)
        
        for sample in tqdm(all_samples, desc=f"Evaluating {split}", unit="sample"):
            
            prediction = classifier.classify_sov_sample(sample, top_k=max(config.TOP_K_VALUES))
            
            gt = prediction['ground_truth']
            subj_correct = prediction['predicted_subject'] == gt[0]
            obj_correct = prediction['predicted_object'] == gt[1]
            verb_correct = prediction['predicted_verb'] == gt[2]
            
            num_correct = int(subj_correct) + int(obj_correct) + int(verb_correct)
            counts_partial[num_correct] += 1
            
            # --- Store labels for metrics ---
            labels_true['subj'].append(gt[0])
            labels_true['obj'].append(gt[1])
            labels_true['verb'].append(gt[2])
            labels_pred['subj'].append(prediction['predicted_subject'])
            labels_pred['obj'].append(prediction['predicted_object'])
            labels_pred['verb'].append(prediction['predicted_verb'])
            
            # --- Update counts ---
            if subj_correct: correct_subj += 1
            if obj_correct: correct_obj += 1
            if verb_correct: correct_verb += 1
            
            total_dists['subj'] += prediction['subject_distance']
            total_dists['obj'] += prediction['object_distance']
            total_dists['verb'] += prediction['verb_distance']

            # --- Penalty ---
            num_incorrect = 3 - num_correct
            penalty_value = (num_incorrect / 3.0)
            if num_incorrect == 3: penalty_value = 1.0 # ensure 0.99... becomes 1.0
            total_penalty += penalty_value
            
            # --- Top-k ---
            for k in config.TOP_K_VALUES:
                s_topk = gt[0] in [p[0] for p in prediction['top_k_subjects'][:k]]
                o_topk = gt[1] in [p[0] for p in prediction['top_k_objects'][:k]]
                v_topk = gt[2] in [p[0] for p in prediction['top_k_verbs'][:k]]
                
                if s_topk: correct_subj_topk[k] += 1
                if o_topk: correct_obj_topk[k] += 1
                if v_topk: correct_verb_topk[k] += 1
                if s_topk and o_topk and v_topk: correct_all_topk[k] += 1
            
            prediction['num_correct'] = num_correct
            prediction['penalty_value'] = penalty_value
            split_results['predictions'].append(prediction)
        
        # --- Calculate final metrics ---
        metrics = {}
        metrics['total_samples'] = total_samples
        
        # Accuracies
        metrics['subject_accuracy'] = correct_subj / total_samples
        metrics['object_accuracy'] = correct_obj / total_samples
        metrics['verb_accuracy'] = correct_verb / total_samples
        metrics['all_correct_accuracy'] = counts_partial[3] / total_samples
        
        # Avg distances
        metrics['avg_subject_distance'] = total_dists['subj'] / total_samples
        metrics['avg_object_distance'] = total_dists['obj'] / total_samples
        metrics['avg_verb_distance'] = total_dists['verb'] / total_samples

        # Partial Correctness
        metrics['none_correct_rate'] = counts_partial[0] / total_samples
        metrics['exactly_1_correct_rate'] = counts_partial[1] / total_samples
        metrics['exactly_2_correct_rate'] = counts_partial[2] / total_samples
        metrics['all_3_correct_rate'] = counts_partial[3] / total_samples
        metrics['partial_understanding_rate'] = (counts_partial[1] + counts_partial[2] + counts_partial[3]) / total_samples
        metrics['avg_penalty'] = total_penalty / total_samples
        
        # Top-k
        for k in config.TOP_K_VALUES:
            metrics[f'subject_top{k}_accuracy'] = correct_subj_topk[k] / total_samples
            metrics[f'object_top{k}_accuracy'] = correct_obj_topk[k] / total_samples
            metrics[f'verb_top{k}_accuracy'] = correct_verb_topk[k] / total_samples
            metrics[f'all_correct_top{k}_accuracy'] = correct_all_topk[k] / total_samples

        # --- Precision/Recall/F1 ---
        all_s_labels = sorted(list(set(labels_true['subj'] + labels_pred['subj'])))
        all_o_labels = sorted(list(set(labels_true['obj'] + labels_pred['obj'])))
        all_v_labels = sorted(list(set(labels_true['verb'] + labels_pred['verb'])))

        s_f1 = f1_score(labels_true['subj'], labels_pred['subj'], labels=all_s_labels, average='macro', zero_division=0)
        o_f1 = f1_score(labels_true['obj'], labels_pred['obj'], labels=all_o_labels, average='macro', zero_division=0)
        v_f1 = f1_score(labels_true['verb'], labels_pred['verb'], labels=all_v_labels, average='macro', zero_division=0)
        
        metrics['subject_f1'] = s_f1
        metrics['object_f1'] = o_f1
        metrics['verb_f1'] = v_f1
        metrics['macro_f1'] = (s_f1 + o_f1 + v_f1) / 3.0
        
        # ... (add precision/recall here if needed) ...
        
        # --- Print Summary ---
        print(f"\n{split.upper()} RESULTS (Total Samples: {total_samples}):")
        print(f"  Top-1 Accs:  S={metrics['subject_accuracy']:.2%}, O={metrics['object_accuracy']:.2%}, V={metrics['verb_accuracy']:.2%}")
        print(f"  All Correct: {metrics['all_correct_accuracy']:.2%}")
        print(f"  Macro F1:    {metrics['macro_f1']:.4f} (S:{s_f1:.4f}, O:{o_f1:.4f}, V:{v_f1:.4f})")
        print(f"  Partial Understanding (>=1 correct): {metrics['partial_understanding_rate']:.2%}")
        print(f"  Avg Penalty: {metrics['avg_penalty']:.3f}")

        split_results['metrics'] = metrics
        results['splits'][split] = split_results
    
    return results
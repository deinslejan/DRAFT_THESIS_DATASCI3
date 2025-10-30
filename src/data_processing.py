"""
Data processing functions for loading and transforming video data.
"""
import cv2
import numpy as np
import random
from collections import defaultdict
import config 

def load_video_frames(video_path, num_frames=64):
    """
    Load and preprocess video frames.

    Args:
        video_path (str): Path to video file
        num_frames (int): Number of frames to sample

    Returns:
        np.array: Preprocessed video frames (C, T, H, W)
    """
    cap = cv2.VideoCapture(video_path)
    frames = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        # Convert BGR to RGB
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame)
    cap.release()

    if not frames:
        return None

    # Sample frames uniformly
    total_frames = len(frames)
    indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
    frames = [frames[i] for i in indices]

    # Resize frames
    resized_frames = [cv2.resize(f, (256, 256)) for f in frames]

    # Center crop
    (h, w) = resized_frames[0].shape[:2]
    th, tw = (224, 224)
    x1 = int(round((w - tw) / 2.))
    y1 = int(round((h - th) / 2.))
    cropped_frames = [f[y1:y1+th, x1:x1+tw, :] for f in resized_frames]

    # Convert to tensor and normalize
    vid_data = np.array(cropped_frames).transpose((3, 0, 1, 2))  # C, T, H, W
    vid_data = vid_data.astype(np.float32) / 255.0

    # Normalize with mean and std
    mean = [0.5, 0.5, 0.5]
    std = [0.5, 0.5, 0.5]
    for i in range(3):
        vid_data[i] = (vid_data[i] - mean[i]) / std[i]

    return vid_data

# Set seeds for reproducibility
random.seed(config.RANDOM_SEED)
np.random.seed(config.RANDOM_SEED)

# ============================================================================
# SOV SENTENCE VALIDATION CONSTANTS
# (These are "private" to the data processing module)
# ============================================================================

VALID_SUBJECTS = ["doctor", "adult", "deaf", "baby"]

VALID_VERBS = [
    "administer", "assess", "check", "consult", "coordinate",
    "discuss", "educate", "examine", "hurt", "listen",
    "manage", "measure", "monitor", "prescribe", "recommend",
    "record", "refer", "report", "rest", "schedule"
]

_BABY_INVALID_VERBS = {
    "prescribe", "administer", "refer", "educate", "coordinate", 
    "discuss", "consult", "recommend", "manage", "check", 
    "record", "monitor", "record", "assess", "examine",
    "report", "measure"
}

_PATIENT_INVALID_VERBS = {
    "prescribe", "administer", "coordinate", "educate"
}

_OBJECT_ALLOWED_VERBS = {
    "room": {"schedule", "manage", "assess"},
    "appointment": {"schedule", "manage", "record", "discuss", "coordinate"},
    "prescription": {"manage", "record", "discuss", "assess", "check", "administer"},
    "dosage": {"measure", "prescribe", "monitor", "check", "manage", "assess", "administer"},
    "temperature": {"measure", "check", "monitor", "record", "assess"},
    "blood": {"check", "examine", "measure", "record", "assess"},
    "blood pressure": {"measure", "check", "monitor", "record", "assess"},
    "pulse": {"measure", "check", "monitor", "record", "assess"},
    "well being": {"assess", "monitor", "check", "discuss", "manage"},
    "therapy": {"prescribe", "refer", "monitor", "discuss", "manage", "recommend", "administer", "coordinate"},
    "treatment": {"prescribe", "refer", "monitor", "assess", "discuss", "manage", "recommend", "administer", "coordinate"},
    "symptom": {"assess", "check", "examine", "monitor", "record", "report", "discuss", "manage"},
    "diagnosis": {"assess", "discuss", "manage", "record", "report", "check"},
    "condition": {"assess", "check", "examine", "monitor", "manage", "discuss", "report"},
    "disease": {"assess", "examine", "monitor", "manage", "discuss", "report"},
    "illness": {"assess", "examine", "monitor", "manage", "discuss", "report"},
    "infection": {"assess", "examine", "monitor", "manage", "discuss", "report"},
    "arthritis": {"assess", "examine", "monitor", "manage", "discuss", "report"},
    "diabetes": {"assess", "examine", "monitor", "manage", "discuss", "report"},
    "hypertension": {"assess", "examine", "monitor", "manage", "discuss", "report"},
    "migraine": {"assess", "examine", "monitor", "manage", "discuss", "report"},
    "headache": {"assess", "examine", "monitor", "manage", "discuss", "report"},
    "fever": {"assess", "examine", "monitor", "manage", "check", "measure"},
    "fatigue": {"assess", "examine", "monitor", "manage", "discuss", "report"},
    "cold": {"assess", "examine", "monitor", "manage", "check"},
    "eye": {"examine", "check", "assess", "manage"},
}

_SUBJECT_INVALID_VERBS = {
    "baby": _BABY_INVALID_VERBS,
    "deaf": _PATIENT_INVALID_VERBS,
    "adult": _PATIENT_INVALID_VERBS,
}

_PERSON_INVALID_VERBS = {
    "measure", "prescribe", "administer", "record", "rest", "schedule"
}

_INVALID_SUBJECT_VERB_PAIRS = {
    ("doctor", "hurt"), ("adult", "hurt"), ("deaf", "hurt"), ("baby", "hurt"),
    ("doctor", "rest"), ("adult", "rest"), ("deaf", "rest"), ("baby", "rest"),
}

_INVALID_VERB_OBJECT_PAIRS = {
    ("hurt", "doctor"), ("hurt", "adult"), ("hurt", "deaf"), ("hurt", "baby"),
    ("hurt", "appointment"), ("hurt", "room"),
    ("rest", "blood pressure"), ("rest", "temperature"), ("rest", "appointment"),
    ("rest", "prescription"), ("rest", "dosage"), ("rest", "pulse"),
    ("schedule", "symptom"), ("schedule", "diagnosis"), ("schedule", "fever"),
    ("record", "appointment"),
}

_INVALID_TRIPLETS = {
    ("doctor", "baby", "hurt"),
    ("adult", "baby", "hurt"),
    ("doctor", "prescription", "prescribe"),
}

def _is_valid_sov_combination(subject, obj, verb):
    """(Private) Check if SOV combination is semantically valid"""
    
    DOCTOR_ONLY_VERBS = {
        "consult": ["adult", "deaf", "baby"],
        "coordinate": ["adult", "deaf", "therapy", "treatment", "appointment"],
        "educate": ["adult", "deaf", "baby"],
        "prescribe": ["dosage", "treatment", "therapy"],
        "schedule": ["appointment", "room"],
    }
    
    if verb == "listen":
        if subject not in ["doctor", "adult"]: return False
        if obj not in ["adult", "deaf", "baby"]: return False
    
    if verb in DOCTOR_ONLY_VERBS:
        if subject != "doctor": return False
        if obj not in DOCTOR_ONLY_VERBS[verb]: return False
    
    if subject in _SUBJECT_INVALID_VERBS:
        if verb in _SUBJECT_INVALID_VERBS[subject]: return False
    
    if obj in _OBJECT_ALLOWED_VERBS:
        if verb not in _OBJECT_ALLOWED_VERBS[obj]: return False
    
    if obj in VALID_SUBJECTS and verb in _PERSON_INVALID_VERBS: return False
    if (subject, verb) in _INVALID_SUBJECT_VERB_PAIRS: return False
    if (verb, obj) in _INVALID_VERB_OBJECT_PAIRS: return False
    if (subject, obj, verb) in _INVALID_TRIPLETS: return False
    
    return True

# ============================================================================
# SOV DATASET GENERATION FUNCTIONS
# ============================================================================

def _get_available_words_by_split(features_dict, dataset, gloss):
    """(Private) Get available video IDs for a gloss, organized by split"""
    if gloss not in dataset:
        return {'train': [], 'val': [], 'test': []}
    
    splits = {'train': [], 'val': [], 'test': []}
    
    for split in ['train', 'val', 'test']:
        if split in dataset[gloss]:
            for video_info in dataset[gloss][split]:
                video_id = video_info['video_id']
                if gloss in features_dict and video_id in features_dict[gloss]:
                    splits[split].append(video_id)
    return splits

def _concatenate_features(subject_features, object_features, verb_features):
    """(Private) Concatenate three feature arrays along temporal dimension"""
    return np.concatenate([subject_features, object_features, verb_features], axis=0)

def _create_sov_sample(features_dict, subject, obj, verb, 
                      subject_vid, object_vid, verb_vid):
    """(Private) Create a single SOV sample by concatenating features"""
    subj_feat = features_dict[subject][subject_vid]
    obj_feat = features_dict[obj][object_vid]
    verb_feat = features_dict[verb][verb_vid]
    
    concatenated = _concatenate_features(subj_feat, obj_feat, verb_feat)
    
    subj_len = subj_feat.shape[0]
    obj_len = obj_feat.shape[0]
    
    return {
        'features': concatenated,
        'gloss_sequence': [subject, obj, verb],
        'video_ids': [subject_vid, object_vid, verb_vid],
        'segment_info': {
            'subject': {'start': 0, 'end': subj_len},
            'object': {'start': subj_len, 'end': subj_len + obj_len},
            'verb': {'start': subj_len + obj_len, 'end': concatenated.shape[0]}
        }
    }

def generate_valid_sov_combinations(dataset, features_dict):
    """
    Generate all valid SOV combinations with available features
    
    Returns:
        list: Valid (subject, object, verb) tuples
    """
    print("\nGenerating valid SOV combinations...")
    print("="*80)
    
    all_nouns = [g for g in dataset.keys() if dataset[g].get('part_of_sentence') == 'noun']
    available_nouns = [n for n in all_nouns if n in features_dict and features_dict[n]]
    
    subjects = [n for n in available_nouns if n in VALID_SUBJECTS]
    objects = [n for n in available_nouns if n != 'doctor']
    verbs = [v for v in VALID_VERBS if v in features_dict and features_dict[v]]
    
    print(f"Available subjects: {len(subjects)} - {subjects}")
    print(f"Available objects: {len(objects)}")
    print(f"Available verbs: {len(verbs)}")
    
    all_combinations = [(s, o, v) for s in subjects for o in objects for v in verbs]
    valid_combinations = [(s, o, v) for s, o, v in all_combinations if _is_valid_sov_combination(s, o, v)]
    
    print(f"\nTotal combinations: {len(all_combinations)}")
    print(f"Valid combinations: {len(valid_combinations)}")
    print("="*80)
    
    return valid_combinations

def create_sov_dataset(features_dict, dataset, valid_combinations):
    """
    Create SOV dataset maintaining train/val/test split integrity
    
    Returns:
        dict: SOV dataset with train/val/test splits and annotations
    """
    print("\nCreating SOV feature dataset...")
    print("="*80)
    
    sov_dataset = {
        'metadata': {
            'num_combinations': len(valid_combinations),
            'samples_per_combo': config.SOV_SAMPLES_PER_COMBO,
            'split_ratios': {'train': config.SOV_TRAIN_RATIO, 'val': config.SOV_VAL_RATIO, 'test': (1 - config.SOV_TRAIN_RATIO - config.SOV_VAL_RATIO)},
            'feature_dim': config.I3D_FEATURE_DIM,
            'description': 'SOV sentences created by concatenating word-level I3D features'
        },
        'combinations': {}
    }
    
    successful_combos = 0
    failed_combos = 0
    
    for combo_idx, (subject, obj, verb) in enumerate(valid_combinations, 1):
        combo_key = f"{subject}_{obj}_{verb}"
        
        subj_splits = _get_available_words_by_split(features_dict, dataset, subject)
        obj_splits = _get_available_words_by_split(features_dict, dataset, obj)
        verb_splits = _get_available_words_by_split(features_dict, dataset, verb)
        
        min_train = min(len(subj_splits['train']), len(obj_splits['train']), len(verb_splits['train']))
        min_val = min(len(subj_splits['val']), len(obj_splits['val']), len(verb_splits['val']))
        min_test = min(len(subj_splits['test']), len(obj_splits['test']), len(verb_splits['test']))
        
        train_samples = int(config.SOV_SAMPLES_PER_COMBO * config.SOV_TRAIN_RATIO)
        val_samples = int(config.SOV_SAMPLES_PER_COMBO * config.SOV_VAL_RATIO)
        test_samples = config.SOV_SAMPLES_PER_COMBO - train_samples - val_samples
        
        # Check availability
        # Note: We need at least 1 video in the pool to use random.choice
        if min_train == 0 or min_val == 0 or min_test == 0:
            print(f"  [{combo_idx}/{len(valid_combinations)}] SKIP {combo_key}: A split has 0 videos")
            failed_combos += 1
            continue
            
        combo_samples = {'train': [], 'val': [], 'test': []}
        
        for split, num_samples in [('train', train_samples), ('val', val_samples), ('test', test_samples)]:
            subj_pool = subj_splits[split]
            obj_pool = obj_splits[split]
            verb_pool = verb_splits[split]

            for _ in range(num_samples):
                sample = _create_sov_sample(
                    features_dict, subject, obj, verb,
                    random.choice(subj_pool),
                    random.choice(obj_pool),
                    random.choice(verb_pool)
                )
                combo_samples[split].append(sample)
        
        sov_dataset['combinations'][combo_key] = combo_samples
        successful_combos += 1
        
        if combo_idx % 50 == 0 or combo_idx == len(valid_combinations):
            print(f"  Progress: {combo_idx}/{len(valid_combinations)} combinations processed")
    
    # Summary statistics
    total_train = sum(len(c['train']) for c in sov_dataset['combinations'].values())
    total_val = sum(len(c['val']) for c in sov_dataset['combinations'].values())
    total_test = sum(len(c['test']) for c in sov_dataset['combinations'].values())
    
    print("\n" + "="*80)
    print("SOV DATASET CREATION SUMMARY")
    print("="*80)
    print(f"Successful combinations: {successful_combos}")
    print(f"Failed combinations: {failed_combos}")
    print(f"Total samples: {total_train + total_val + total_test}")
    print(f"  Train: {total_train}")
    print(f"  Val: {total_val}")
    print(f"  Test: {total_test}")
    print("="*80)
    
    return sov_dataset
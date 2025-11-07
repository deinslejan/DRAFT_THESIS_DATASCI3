"""
Script to create the SOV (Subject-Object-Verb) concatenated feature dataset.
"""
import pickle
import json
import os
import numpy as np # Needed for the JSON encoder
import config_exp2 as config # CHANGED for Experiment 2

# Import our new data processing logic
from src.data_processing import (
    generate_valid_sov_combinations, 
    create_sov_dataset
)

def load_data():
    """Loads the I3D features and dataset JSON."""
    features_path = config.FEATURES_OUTPUT_FILE
    dataset_path = config.DATASET_JSON
    
    if not os.path.exists(features_path):
        print(f"\n[ERROR] Features file not found: {features_path}")
        print("Please run `python -m scripts.create_prealigned_features` first.")
        return None, None
    
    if not os.path.exists(dataset_path):
        print(f"\n[ERROR] Dataset JSON not found: {dataset_path}")
        return None, None

    print(f"\nLoading features from: {features_path}")
    with open(features_path, 'rb') as f:
        features_dict = pickle.load(f)
    
    print(f"Loading dataset from: {dataset_path}")
    with open(dataset_path, 'r') as f:
        dataset = json.load(f)
    
    return features_dict, dataset

class NumpyEncoder(json.JSONEncoder):
    """ Custom encoder for numpy data types """
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return super(NumpyEncoder, self).default(obj)

def main():
    """Main execution function"""
    print("="*80)
    print("STARTING: SOV FEATURE DATASET CREATION (EXPERIMENT 2)") # Title updated
    print("="*80)
    
    # 1. Load data
    features_dict, dataset = load_data()
    if features_dict is None:
        return
    
    # 2. Generate valid combinations
    valid_combinations = generate_valid_sov_combinations(dataset, features_dict)
    
    if not valid_combinations:
        print("\n[ERROR] No valid SOV combinations found!")
        return
    
    # 3. Create SOV dataset
    sov_dataset = create_sov_dataset(
        features_dict=features_dict,
        dataset=dataset,
        valid_combinations=valid_combinations
    )
    
    # 4. Save pickle dataset (with features)
    output_path = config.SOV_FEATURE_DATASET_PKL
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    with open(output_path, 'wb') as f:
        pickle.dump(sov_dataset, f)
    
    print(f"\n[OK] SOV feature dataset saved to: {output_path}")
    
    # 5. Save JSON version (human-readable, without features)
    json_output_path = config.SOV_FEATURE_DATASET_JSON
    
    # --- THIS IS THE FIX ---
    # Create the directory if it doesn't exist before writing the file
    os.makedirs(os.path.dirname(json_output_path), exist_ok=True)
    # --- END FIX ---

    json_data = {
        'metadata': sov_dataset['metadata'],
        'combinations': {
            combo_key: {
                split: [
                    {
                        'gloss_sequence': sample['gloss_sequence'],
                        'video_ids': sample['video_ids'],
                        'feature_shape': sample['features'].shape,
                        'segment_info': sample['segment_info']
                    }
                    for sample in samples
                ]
                for split, samples in combo_data.items()
            }
            for combo_key, combo_data in sov_dataset['combinations'].items()
        }
    }
    
    with open(json_output_path, 'w') as f:
        json.dump(json_data, f, indent=2, cls=NumpyEncoder)
    
    print(f"[OK] Human-readable JSON summary saved to: {json_output_path}")
    print("="*80)

if __name__ == '__main__':
    main()
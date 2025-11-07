"""
Phase 2: Script to reformat raw pixel features for the DTW pipeline (Experiment #2).

This script loads the 'raw_pixel_features.pkl' file created in Phase 1
and formats it to match the 'i3d_features.pkl' structure.
"""
import os
import json
import pickle
import numpy as np
from collections import defaultdict

# Import config and utils from your src folder
import config_exp2 as config
from src.utils import find_video

def load_my_new_features():
    """
    Loads the "raw_pixel_features.pkl" file that you generated in Phase 1.
    """
    
    # Define the path to your pre-generated raw pixel data
    feature_data_path = os.path.join(config.PROCESSED_DATA_DIR, "raw_pixel_features.pkl")
    
    print(f"Loading raw pixel feature data from: {feature_data_path}...")
    
    if not os.path.exists(feature_data_path):
        print("="*80)
        print(f"[ERROR] Raw feature file not found at: {feature_data_path}")
        print("You must run 'scripts/create_raw_pixel_features.py' first.")
        print("="*80)
        raise FileNotFoundError(f"Raw pixel data not found at {feature_data_path}")
    
    with open(feature_data_path, 'rb') as f:
        my_feature_data = pickle.load(f)
        
    # my_feature_data MUST be in the format: {"video_id_A": np.array, ...}
    return my_feature_data

def main():
    """Main execution function"""
    print("="*80)
    print("STARTING: Phase 2 - Re-formatting Features for Pipeline (Experiment #2)")
    print("="*80)

    # 1. Load dataset.json to get the gloss-to-video_id mapping
    print(f"Loading dataset from {config.DATASET_JSON}...")
    try:
        with open(config.DATASET_JSON, 'r') as f:
            dataset = json.load(f)
    except FileNotFoundError:
        print(f"[ERROR] Dataset JSON not found at {config.DATASET_JSON}")
        return

    # 2. Load your new pre-aligned features
    try:
        new_features_map = load_my_new_features()
        print(f"Successfully loaded {len(new_features_map)} pre-aligned features.")
    except Exception as e:
        print(f"\n[ERROR] Failed to load new features: {e}")
        return

    # 3. Re-structure the features into the required nested dictionary format
    print("Re-structuring features...")
    all_features_exp2 = defaultdict(dict)
    video_count = 0
    total_videos = 0
    
    for gloss, data in dataset.items():
        for split in ['train', 'val', 'test']:
            if split not in data:
                continue
            for item in data[split]:
                total_videos += 1
                video_id = item['video_id']
                
                if video_id in new_features_map:
                    feature_data = new_features_map[video_id]
                    if isinstance(feature_data, np.ndarray) and feature_data.ndim == 2:
                        all_features_exp2[gloss][video_id] = feature_data
                        video_count += 1
    
    print(f"Structured {video_count} features out of {total_videos} total videos.")

    # 4. Save the new feature file
    # This is the file the pipeline will use
    output_file = config.FEATURES_OUTPUT_FILE
    
    print(f"Saving Experiment #2 features to {output_file}...")
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, 'wb') as f:
        pickle.dump(dict(all_features_exp2), f)
    
    print("Phase 2: Re-formatting complete!")
    print("="*80)

if __name__ == '__main__':
    main()
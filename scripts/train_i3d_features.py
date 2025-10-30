"""
Script to extract I3D features for the entire ASL dataset.
Imports logic from the `src/` directory.
"""
import os
import json
import pickle
from collections import defaultdict
import config  # Import our new root config file

# Import our new, refactored logic
from src.feature_extraction import I3DFeatureExtractor
from src.utils import find_video

def main():
    """
    Main execution function.
    """
    # 1. Load dataset JSON
    print(f"Loading dataset from {config.DATASET_JSON}...")
    try:
        with open(config.DATASET_JSON, 'r') as f:
            dataset = json.load(f)
        print(f"Loaded {len(dataset)} glosses")
    except FileNotFoundError:
        print(f"ERROR: Dataset JSON not found at {config.DATASET_JSON}")
        return

    # 2. Initialize feature extractor
    extractor = I3DFeatureExtractor(
        weights_path=config.I3D_WEIGHTS_PATH, 
        num_frames=config.NUM_FRAMES
    )

    # 3. Loop through dataset and extract features
    # (This logic is from your old `extract_dataset_features` method)
    print("\nExtracting features from all videos...")
    print("="*80)
    
    all_features = defaultdict(dict)
    video_count = 0
    total_videos = sum(len(data['train']) + len(data['val']) + len(data['test']) 
                       for data in dataset.values())
    
    for gloss, data in dataset.items():
        print(f"\n--- Processing gloss: {gloss} ---")
        
        for split in ['train', 'val', 'test']:
            for item in data[split]:
                video_id = item['video_id']
                
                # Find video file
                video_path = find_video(video_id, config.VIDEO_DIRS)
                
                if video_path:
                    video_count += 1
                    print(f"  [{video_count}/{total_videos}] {split:5s} | {video_id} ", end='')
                    
                    # Use the extractor
                    features = extractor.extract_features(video_path)
                    
                    if features is not None:
                        all_features[gloss][video_id] = features
                        print(f"✓ ({features.shape})")
                    else:
                        print("✗ Failed")
                else:
                    print(f"      WARNING: Video not found - {video_id}")

    print("\n" + "="*80)
    print(f"Feature extraction complete!")
    print(f"Total glosses: {len(all_features)}")
    print(f"Total videos processed: {video_count}")
    
    # 4. Save features
    output_file = config.FEATURES_OUTPUT_FILE
    print(f"Saving features to {output_file}...")
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, 'wb') as f:
        # Note: Your old code saved as dict(all_features). Keeping that.
        pickle.dump(dict(all_features), f)
    print("Features saved successfully!")
    print("="*80)


if __name__ == '__main__':
    main()
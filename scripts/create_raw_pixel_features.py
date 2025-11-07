"""
Script to create a feature dataset from raw, vectorized video pixels (Experiment #2).
This creates features by resizing and flattening video frames,
using NO pre-trained models (like I3D or MediaPipe).
"""
import os
import json
import pickle
import cv2
import numpy as np
from collections import defaultdict
from tqdm import tqdm

import config_exp2 as config
from src.utils import find_video 

# --- CONFIGURATION ---
# We sample the same number of frames as I3D
FRAME_SAMPLE_COUNT = config.NUM_FRAMES  # e.g., 64
# We resize to a small image to keep the vector manageable
# 32x32 pixels = 32*32*3 = 3072 features. This is already very large for DTW!
RESIZE_DIM = 32          
FEATURE_DIM = RESIZE_DIM * RESIZE_DIM * 3  # 3,072
# ---------------------

def vectorize_video_frames(video_path, num_frames=FRAME_SAMPLE_COUNT, resize_dim=RESIZE_DIM):
    """
    Loads video, samples frames, resizes them, and flattens them into vectors.
    Returns: A numpy array of shape (num_frames, feature_dim), e.g., (64, 3072)
    """
    cap = cv2.VideoCapture(video_path)
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame)
    cap.release()

    if not frames:
        return None

    # 1. Sample frames uniformly (same as your I3D preprocessing)
    total_frames = len(frames)
    indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
    sampled_frames = [frames[i] for i in indices]

    # 2. Resize frames
    resized_frames = [cv2.resize(f, (resize_dim, resize_dim)) for f in sampled_frames]

    # 3. Flatten each frame (from 32x32x3 to 3072)
    flattened_frames = [f.flatten() for f in resized_frames]
    
    # 4. Stack into a (T, D) numpy array
    feature_array = np.array(flattened_frames, dtype=np.float32)
    
    # 5. Simple Scaling (normalize pixel values from 0-255 to 0-1)
    feature_array = feature_array / 255.0
    
    return feature_array

def main():
    """Main execution function"""
    print("="*80)
    print("STARTING: Raw Pixel Vectorization (Experiment #2)")
    print(f"Target vector: {FRAME_SAMPLE_COUNT} frames, {FEATURE_DIM} dimensions per frame")
    print("="*80)

    # 1. Load dataset.json
    print(f"Loading dataset from {config.DATASET_JSON}...")
    try:
        with open(config.DATASET_JSON, 'r') as f:
            dataset = json.load(f)
        print(f"Loaded {len(dataset)} glosses")
    except FileNotFoundError:
        print(f"[ERROR] Dataset JSON not found at {config.DATASET_JSON}")
        return

    # 2. Loop through all videos and create the nested feature dictionary
    # This script mimics 'train_i3d_features.py'
    print("\nVectorizing raw pixels from all videos...")
    print("="*80)
    
    all_features = defaultdict(dict)
    video_count = 0
    total_videos = sum(len(data['train']) + len(data['val']) + len(data['test']) 
                       for data in dataset.values() if 'train' in data and 'val' in data and 'test' in data)
    
    for gloss, data in dataset.items():
        print(f"\n--- Processing gloss: {gloss} ---")
        
        for split in ['train', 'val', 'test']:
            if split not in data:
                continue
            for item in data[split]:
                video_id = item['video_id']
                
                # Find video file
                video_path = find_video(video_id, config.VIDEO_DIRS)
                
                if video_path:
                    video_count += 1
                    print(f"  [{video_count}/{total_videos}] {split:5s} | {video_id} ", end='')
                    
                    # Use our new vectorization function
                    features = vectorize_video_frames(video_path)
                    
                    if features is not None and features.shape == (FRAME_SAMPLE_COUNT, FEATURE_DIM):
                        all_features[gloss][video_id] = features
                        print(f"✓ ({features.shape})")
                    else:
                        print(f"✗ Failed (shape mismatch or empty)")
                else:
                    print(f"      WARNING: Video not found - {video_id}")

    print("\n" + "="*80)
    print(f"Raw pixel vectorization complete!")
    print(f"Total glosses: {len(all_features)}")
    print(f"Total videos processed: {video_count}")
    
    # 3. Save the new feature file
    output_file = config.FEATURES_OUTPUT_FILE # This comes from config_exp2.py
    print(f"Saving features to {output_file}...")
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, 'wb') as f:
        pickle.dump(dict(all_features), f)
    print("Features saved successfully!")
    print("="*80)


if __name__ == '__main__':
    main()
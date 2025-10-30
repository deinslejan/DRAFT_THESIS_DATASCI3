"""
Script to evaluate word-level DTW classification.
Imports the WordDTWClassifier from src/alignment.py
"""
import pickle
import json
import os
import config  # Import our root config file

# Import our new, consolidated alignment logic
from src.alignment import WordDTWClassifier

def load_data():
    """Loads the I3D features and dataset JSON."""
    features_path = config.FEATURES_OUTPUT_FILE
    dataset_path = config.DATASET_JSON
    
    # Check if features exist
    if not os.path.exists(features_path):
        print(f"\n[ERROR] Features file not found: {features_path}")
        print("Please run `python -m scripts.train_i3d_features` first.")
        return None, None
    
    # Check if dataset JSON exists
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

def main():
    """Main evaluation function"""
    print("="*80)
    print("STARTING: WORD-LEVEL DTW EVALUATION")
    print("="*80)
    
    # 1. Load data
    features_dict, dataset = load_data()
    if features_dict is None:
        return

    # 2. Find templates file
    # (Using the improved filenames from our last step)
    templates_multi_path = config.TRAIN_TEMPLATES_FILE.replace('.pkl', '_multi.pkl')
    
    if os.path.exists(templates_multi_path):
        templates_path = templates_multi_path
        output_suffix = "_multi"
    else:
        print(f"\n[ERROR] Multi-templates not found at {templates_multi_path}")
        print("Please run `python -m scripts.create_multi_templates` first.")
        return
    
    # 3. Initialize classifier
    classifier = WordDTWClassifier(templates_path)
    
    # 4. Evaluate all splits
    all_results = {}
    for split in ['train', 'val', 'test']:
        split_results = classifier.evaluate(features_dict, dataset, split=split)
        if split_results:
            all_results[split] = split_results
    
    # 5. Save results
    output_path = config.EVALUATION_RESULTS_FILE.replace('.json', f'_word_dtw{output_suffix}.json')
    print(f"\n[OK] Results saved to: {output_path}")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    
    print("\n" + "="*80)
    print("EVALUATION COMPLETE - ALL SPLITS")
    print("="*80)
    print(f"\nFinal Metrics Summary:")
    for split, results in all_results.items():
        print(f"\n{split.upper()}:")
        print(f"  Top-1 Accuracy: {results['accuracies']['top_1']:.2f}%")
        print(f"  Macro F1:       {results['metrics']['f1_macro']:.4f}")
    print("="*80)

if __name__ == '__main__':
    main()
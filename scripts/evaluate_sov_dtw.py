"""
Script to evaluate SOV DTW classification.
Imports logic from src/alignment.py
"""
import pickle
import json
import os
import argparse
import config

# Import our new evaluation logic
from src.alignment import SOVDTWClassifier, evaluate_sov_dataset

def main():
    """Main execution function"""
    parser = argparse.ArgumentParser(description='Evaluate SOV DTW Classification')
    parser.add_argument('--test-only', action='store_true', help='Evaluate only test split')
    parser.add_argument('--splits', nargs='+', choices=['train', 'val', 'test'], help='Specific splits to evaluate')
    args = parser.parse_args()
    
    if args.test_only:
        splits_to_eval = ['test']
    elif args.splits:
        splits_to_eval = args.splits
    else:
        splits_to_eval = ['train', 'val', 'test']
    
    print("="*80)
    print("STARTING: SOV DTW EVALUATION")
    print(f"Splits: {', '.join(splits_to_eval)}")
    print("="*80)
    
    # 1. Load SOV feature dataset
    sov_dataset_path = os.path.join(config.PROCESSED_DATA_DIR, 'sov_feature_dataset.pkl')
    if not os.path.exists(sov_dataset_path):
        print(f"\n[ERROR] SOV dataset not found: {sov_dataset_path}")
        print("Please run `python -m scripts.create_sov_feature_dataset` first.")
        return
    
    print(f"Loading SOV feature dataset from: {sov_dataset_path}")
    with open(sov_dataset_path, 'rb') as f:
        sov_dataset = pickle.load(f)
    
    # 2. Find templates file
    templates_path = config.TRAIN_TEMPLATES_FILE.replace('.pkl', '_multi.pkl')
    if not os.path.exists(templates_path):
        print(f"\n[ERROR] Multi-templates not found: {templates_path}")
        print("Please run `python -m scripts.create_multi_templates` first.")
        return
        
    # 3. Initialize classifier
    classifier = SOVDTWClassifier(templates_path)
    
    # 4. Run evaluation
    results = evaluate_sov_dataset(
        classifier, 
        sov_dataset, 
        splits_to_eval=splits_to_eval
    )
    
    # 5. Save results
    if splits_to_eval == ['test']:
        json_path = os.path.join(config.RESULTS_DIR, 'sov_dtw_evaluation_test.json')
        pkl_path = os.path.join(config.RESULTS_DIR, 'sov_dtw_evaluation_test_full.pkl')
    else:
        json_path = os.path.join(config.RESULTS_DIR, 'sov_dtw_evaluation.json')
        pkl_path = os.path.join(config.RESULTS_DIR, 'sov_dtw_evaluation_full.pkl')

    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    
    # Save full pickle results (with all predictions)
    with open(pkl_path, 'wb') as f:
        pickle.dump(results, f)
    print(f"\n[OK] Full results (with all predictions) saved to: {pkl_path}")

    # Create and save JSON summary (without bulky predictions)
    json_results = {
        'metadata': results.get('metadata', {}),
        'splits': {
            split: {
                'metrics': data['metrics'],
                'total_samples': data['metrics'].get('total_samples', 0)
            }
            for split, data in results.get('splits', {}).items()
        }
    }
    with open(json_path, 'w') as f:
        json.dump(json_results, f, indent=2)
    print(f"[OK] Summary results (metrics only) saved to: {json_path}")
    print("="*80)

if __name__ == '__main__':
    main()
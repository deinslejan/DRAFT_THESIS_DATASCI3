"""
Script to evaluate SOV DTW classification.
Imports logic from src/alignment.py
"""
import pickle
import json
import os
import argparse
import config_exp2 as config  # CHANGED: Import config_exp2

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
    print("STARTING: SOV DTW EVALUATION (EXPERIMENT 2)") # CHANGED: Title
    print(f"Splits: {', '.join(splits_to_eval)}")
    print("="*80)
    
    # 1. Load SOV feature dataset
    # CHANGED: Use new config variable
    sov_dataset_path = config.SOV_FEATURE_DATASET_PKL
    if not os.path.exists(sov_dataset_path):
        print(f"\n[ERROR] SOV dataset not found: {sov_dataset_path}")
        # CHANGED: Updated error message
        print("Please run `python -m scripts.create_sov_feature_dataset` (using config_exp2) first.")
        return
    
    print(f"Loading SOV feature dataset from: {sov_dataset_path}")
    with open(sov_dataset_path, 'rb') as f:
        sov_dataset = pickle.load(f)
    
    # 2. Find templates file
    # CHANGED: Use new config variable
    templates_path = config.TRAIN_TEMPLATES_FILE
    if not os.path.exists(templates_path):
        print(f"\n[ERROR] Multi-templates not found: {templates_path}")
        # CHANGED: Updated error message
        print("Please run `python -m scripts.create_multi_templates` (using config_exp2) first.")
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
    # CHANGED: Use new config variables
    if splits_to_eval == ['test']:
        json_path = config.SOV_DTW_EVAL_TEST_JSON
        pkl_path = config.SOV_DTW_EVAL_TEST_PKL
    else:
        json_path = config.SOV_DTW_EVAL_JSON
        pkl_path = config.SOV_DTW_EVAL_PKL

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
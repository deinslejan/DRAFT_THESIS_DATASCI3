"""
Script to evaluate SOV translation with graduated penalties.
"""
import os
import pickle
import json
import argparse
import config_exp2 as config  # CHANGED: Import config_exp2

# Import our T5 logic from src/
from src.translation import T5Translator, evaluate_sov_translation

def main():
    """Main execution function"""
    parser = argparse.ArgumentParser(description='Evaluate SOV Translation with T5')
    parser.add_argument('--test-only', action='store_true', help='Evaluate only test split')
    parser.add_argument('--splits', nargs='+', choices=['train', 'val', 'test'], help='Specific splits')
    args = parser.parse_args()
    
    if args.test_only:
        splits_to_eval = ['test']
    elif args.splits:
        splits_to_eval = args.splits
    else:
        splits_to_eval = ['train', 'val', 'test']
    
    print("="*80)
    print("SOV TRANSLATION EVALUATION SCRIPT (EXPERIMENT 2)") # CHANGED: Title
    print(f"Splits: {', '.join(splits_to_eval)}")
    print("="*80)
    
    # 1. Load DTW evaluation results
    # CHANGED: Use new config variables
    if splits_to_eval == ['test']:
        dtw_results_path = config.SOV_DTW_EVAL_TEST_PKL
    else:
        dtw_results_path = config.SOV_DTW_EVAL_PKL
    
    if not os.path.exists(dtw_results_path):
        print(f"\n[ERROR] DTW results not found: {dtw_results_path}")
        # CHANGED: Updated error message
        print("Please run `python -m scripts.evaluate_sov_dtw` (using config_exp2) first.")
        return
        
    print(f"Loading DTW results from: {dtw_results_path}")
    with open(dtw_results_path, 'rb') as f:
        dtw_results = pickle.load(f)
    
    # 2. Initialize T5 translator
    # (This path is correct, as we re-use the same T5 model)
    t5_model_path = config.T5_MODEL_OUTPUT_DIR
    if not os.path.exists(t5_model_path):
        print(f"\n[ERROR] T5 model not found at {t5_model_path}")
        print("Please run `python -m scripts.train_t5_translator` first.")
        return
    
    # This time, we load our fine-tuned model from its path
    translator = T5Translator(model_name_or_path=t5_model_path)
    
    # 3. Evaluate
    results = evaluate_sov_translation(
        translator, 
        dtw_results, 
        splits_to_eval=splits_to_eval
    )
    
    # 4. Save results
    # CHANGED: Use new config variables
    if splits_to_eval == ['test']:
        json_path = config.SOV_TRANS_EVAL_TEST_JSON
        pkl_path = config.SOV_TRANS_EVAL_TEST_PKL
    else:
        json_path = config.SOV_TRANS_EVAL_JSON
        pkl_path = config.SOV_TRANS_EVAL_PKL

    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    
    # Save full pickle results
    with open(pkl_path, 'wb') as f:
        pickle.dump(results, f)
    print(f"\n[OK] Full translation results saved to: {pkl_path}")

    # Save JSON summary
    json_results = {
        'metadata': results.get('metadata', {}),
        'splits': {
            split: {
                'metrics': data['metrics'],
                'sample_translations': data['translations'][:10] # Save first 10
            }
            for split, data in results.get('splits', {}).items()
        }
    }
    with open(json_path, 'w') as f:
        json.dump(json_results, f, indent=2)
    print(f"[OK] Summary translation results saved to: {json_path}")
    print("="*80)

if __name__ == '__main__':
    main()
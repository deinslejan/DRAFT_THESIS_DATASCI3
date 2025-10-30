"""
Script to create multi-templates (K-Means + DBA) for DTW classification.
"""
import pickle
import json
import config  # Import our root config file
from src.alignment import create_multi_templates # Import our new logic

def load_data():
    """Loads the I3D features and dataset JSON."""
    features_path = config.FEATURES_OUTPUT_FILE
    dataset_path = config.DATASET_JSON
    
    print(f"Loading features from: {features_path}")
    with open(features_path, 'rb') as f:
        features_dict = pickle.load(f)
    
    print(f"Loading dataset from: {dataset_path}")
    with open(dataset_path, 'r') as f:
        dataset = json.load(f)
    
    return features_dict, dataset

def main():
    """Main execution function"""
    print("="*80)
    print("STARTING: MULTI-TEMPLATE CREATION")
    print("="*80)
    
    # 1. Load data
    try:
        features_dict, dataset = load_data()
    except FileNotFoundError as e:
        print(f"\n[ERROR] Could not load data: {e}")
        print("Please run `python -m scripts.train_i3d_features` first.")
        return

    # 2. Create multi-templates (using our logic from src/)
    multi_templates = create_multi_templates(
        features_dict, 
        dataset
    )
    
    # 3. Save multi-templates
    output_path = config.TRAIN_TEMPLATES_FILE.replace('.pkl', '_multi.pkl')
    print(f"\n[OK] Saving multi-templates to: {output_path}")
    with open(output_path, 'wb') as f:
        pickle.dump(multi_templates, f)
    
    # 4. Print statistics
    print("\n" + "="*80)
    print("STATISTICS")
    print("="*80)
    
    total_templates = sum(len(t) for t in multi_templates.values())
    avg_templates = total_templates / len(multi_templates) if multi_templates else 0
    
    print(f"Total classes: {len(multi_templates)}")
    print(f"Total templates: {total_templates}")
    print(f"Avg templates per class: {avg_templates:.2f}")
    print("="*80)

if __name__ == '__main__':
    main()
"""
Script to fine-tune the T5 translator model.
"""
import os
import config

# Import our T5 logic from src/
from src.translation import T5Translator, GestureToSentenceDataset

def main():
    """Train T5 translator"""
    print("\n" + "="*80)
    print("T5 TRANSLATOR - TRAINING SCRIPT")
    print("="*80 + "\n")
    
    # Paths
    csv_path = config.T5_TRAINING_DATA_PATH
    output_dir = config.T5_MODEL_OUTPUT_DIR
    
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Initialize T5 translator
    # We load the base model from Hugging Face
    translator = T5Translator(model_name_or_path=config.T5_MODEL_NAME)
    
    # 2. Create datasets
    print("\nLoading datasets...")
    train_dataset = GestureToSentenceDataset(csv_path, translator.tokenizer, split='train')
    val_dataset = GestureToSentenceDataset(csv_path, translator.tokenizer, split='val')
    
    # 3. Train
    translator.train(train_dataset, val_dataset, output_dir)
    
    # 4. Test translation
    print("\n" + "="*80)
    print("Testing translations with final model...")
    print("="*80)
    
    test_sequences = [
        ["doctor", "arthritis", "assess"],
        ["doctor", "hypertension", "check"],
    ]
    
    translations = translator.translate(test_sequences)
    
    for i, seq in enumerate(test_sequences):
        print(f"\n  Input:  {' '.join(seq)}")
        print(f"  Output: {translations[i]}")
    
    print("\n✓ Training complete! Model saved to:", output_dir)

if __name__ == "__main__":
    main()
"""
Core logic for T5 translation, training, and evaluation.
Includes T5 model class, training/inference, and metric calculation
(BERTScore, METEOR, Graduated Penalties).
"""
import torch
import numpy as np
import pandas as pd
from torch.utils.data import Dataset
from transformers import (
    T5Tokenizer, 
    T5ForConditionalGeneration,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
    DataCollatorForSeq2Seq
)
from bert_score import score as bert_score_fn
from nltk.translate.meteor_score import meteor_score
from nltk.tokenize import word_tokenize
from tqdm import tqdm
import nltk
import config

# --- NLTK setup ---
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

# ============================================================================
# 1. T5 MODEL CLASS
# ============================================================================

class T5Translator:
    """T5-based gesture sequence to sentence translator"""
    
    def __init__(self, model_name_or_path: str = "t5-base"):
        """
        Loads a T5 model from Hugging Face or a local path.
        """
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Loading T5 model from: {model_name_or_path}")
        print(f"Using device: {self.device}")
        
        self.tokenizer = T5Tokenizer.from_pretrained(model_name_or_path)
        self.model = T5ForConditionalGeneration.from_pretrained(model_name_or_path)
        self.model.to(self.device)
        self.model.eval() # Default to eval mode
        
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
    
    def train(self, train_dataset, val_dataset, output_dir: str):
        """Fine-tune T5 model"""
        
        self.model.train() # Set to train mode
        self.model.gradient_checkpointing_enable()
        
        training_args = Seq2SeqTrainingArguments(
            output_dir=output_dir,
            num_train_epochs=config.T5_NUM_EPOCHS,
            per_device_train_batch_size=config.T5_BATCH_SIZE,
            per_device_eval_batch_size=config.T5_BATCH_SIZE,
            learning_rate=config.T5_LEARNING_RATE,
            weight_decay=0.01,
            warmup_steps=500,
            logging_dir=f'{output_dir}/logs',
            logging_steps=50,
            eval_strategy="epoch",
            save_strategy="epoch",
            save_total_limit=2,
            fp16=torch.cuda.is_available(),
            gradient_accumulation_steps=config.T5_GRADIENT_ACCUMULATION_STEPS,
            predict_with_generate=True,
            generation_max_length=config.T5_MAX_TARGET_LENGTH,
            #
            # Your old script had these, which are good!
            metric_for_best_model="eval_loss",
            greater_is_better=False,
            save_safetensors=False, 
        )
        
        data_collator = DataCollatorForSeq2Seq(tokenizer=self.tokenizer, model=self.model)
        
        trainer = Seq2SeqTrainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            data_collator=data_collator,
            tokenizer=self.tokenizer,
        )
        
        print("\n" + "="*80)
        print("Starting T5 fine-tuning...")
        print("="*80)
        
        trainer.train()
        
        print(f"\nSaving model to {output_dir}")
        trainer.save_model(output_dir)
        self.tokenizer.save_pretrained(output_dir)
        print("✓ Training complete!")
    
    def translate(self, gloss_sequences: list):
        """
        Translate a BATCH of gloss sequences to English sentences
        """
        self.model.eval() # Ensure eval mode
        
        # Format input as space-separated glosses
        input_texts = [' '.join(seq) for seq in gloss_sequences]
        
        # Tokenize
        inputs = self.tokenizer(
            input_texts,
            return_tensors='pt',
            max_length=config.T5_MAX_INPUT_LENGTH,
            truncation=True,
            padding=True
        ).to(self.device)
        
        # Generate translation
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_length=config.T5_MAX_TARGET_LENGTH,
                num_beams=config.T5_NUM_BEAMS,
                early_stopping=True
            )
        
        # Decode
        translations = [self.tokenizer.decode(out, skip_special_tokens=True) for out in outputs]
        return translations

# ============================================================================
# 2. DATASET CLASS (for training)
# ============================================================================

class GestureToSentenceDataset(Dataset):
    """Dataset for gesture sequence -> sentence pairs"""
    
    def __init__(self, csv_path: str, tokenizer, split: str):
        self.tokenizer = tokenizer
        self.split = split
        
        df = pd.read_csv(csv_path)
        # Note: Your original file loaded dataset.json but didn't seem to use it
        # This implementation uses the whole CSV.
        # We can add train/val splitting logic here if needed.
        
        self.samples = []
        for _, row in df.iterrows():
            gesture_sequence = f"{row['subject']} {row['object']} {row['verb']}"
            self.samples.append({
                'input': gesture_sequence.lower(),
                'target': row['sentence']
            })
        
        # Simple 80/20 split based on index
        # This is a basic way to get train/val from one file
        num_samples = len(self.samples)
        if split == 'train':
            self.samples = self.samples[:int(num_samples * 0.8)]
        else: # 'val'
            self.samples = self.samples[int(num_samples * 0.8):]

        print(f"Loaded {len(self.samples)} samples for {split} split")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        # Tokenize input (gesture sequence)
        input_encoding = self.tokenizer(
            sample['input'],
            max_length=config.T5_MAX_INPUT_LENGTH,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        # Tokenize target (sentence)
        target_encoding = self.tokenizer(
            sample['target'],
            max_length=config.T5_MAX_TARGET_LENGTH,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        return {
            'input_ids': input_encoding['input_ids'].squeeze(),
            'attention_mask': input_encoding['attention_mask'].squeeze(),
            'labels': target_encoding['input_ids'].squeeze()
        }

# ============================================================================
# 3. EVALUATION LOGIC
# ============================================================================

def _generate_reference_sentence(subject, obj, verb):
    """(Private) Generate a simple rule-based reference sentence."""
    subj_det = "The"
    obj_det = "the"
    obj_formatted = obj.replace('_', ' ')
    verb_formatted = verb
    
    # Simple verb conjugation
    if verb_formatted.endswith('e'): verb_formatted += 's'
    elif verb_formatted.endswith(('s', 'x', 'z', 'ch', 'sh')): verb_formatted += 'es'
    elif verb_formatted.endswith('y') and verb_formatted[-2] not in 'aeiou': verb_formatted = verb_formatted[:-1] + 'ies'
    else: verb_formatted += 's'
    
    return f"{subj_det} {subject} {verb_formatted} {obj_det} {obj_formatted}."

def _calculate_meteor(prediction, reference):
    """(Private) Calculate METEOR for a single prediction."""
    pred_tokens = word_tokenize(prediction.lower())
    ref_tokens = word_tokenize(reference.lower())
    return meteor_score([ref_tokens], pred_tokens)

def evaluate_sov_translation(translator: T5Translator, dtw_results: dict, splits_to_eval: list):
    """
    Evaluate SOV translation with graduated penalty based on DTW errors.
    """
    print("\n" + "="*80)
    print("EVALUATING SOV TRANSLATION")
    print(f"Evaluating splits: {', '.join(splits_to_eval)}")
    print("="*80)
    
    results = {
        'metadata': dtw_results.get('metadata', {}),
        'splits': {}
    }
    
    for split in splits_to_eval:
        if split not in dtw_results['splits']:
            print(f"Split '{split}' not found in DTW results. Skipping.")
            continue
            
        print(f"\n{'='*80}\nEvaluating {split.upper()} split\n{'='*80}")
        
        split_data = dtw_results['splits'][split]
        dtw_predictions = split_data['predictions']
        
        split_results = {
            'translations': [],
            'metrics': {},
            'total_samples': len(dtw_predictions)
        }
        
        # --- Prepare data for batch processing ---
        all_pred_glosses = []
        all_ref_sentences = []
        all_penalty_multipliers = []
        
        counts_partial = {0: 0, 1: 0, 2: 0, 3: 0} # 0/3, 1/3, 2/3, 3/3 correct
        
        for pred_record in dtw_predictions:
            gt = pred_record['ground_truth']
            predicted_glosses = [
                pred_record['predicted_subject'], 
                pred_record['predicted_object'], 
                pred_record['predicted_verb']
            ]
            num_correct = pred_record.get('num_correct', 0)
            
            counts_partial[num_correct] += 1
            
            # 1. Store predicted glosses for T5
            all_pred_glosses.append(predicted_glosses)
            
            # 2. Generate reference sentence
            all_ref_sentences.append(_generate_reference_sentence(gt[0], gt[1], gt[2]))
            
            # 3. Calculate penalty multiplier
            num_incorrect = 3 - num_correct
            if num_incorrect == 0: penalty_multiplier = 1.0
            elif num_incorrect == 1: penalty_multiplier = 1.0 - 0.33 # 0.67
            elif num_incorrect == 2: penalty_multiplier = 1.0 - 0.67 # 0.33
            else: penalty_multiplier = 0.0
            all_penalty_multipliers.append(penalty_multiplier)

       # --- Run T5 translation in smaller batches ---
        batch_size = 16 # Adjust this based on your GPU memory (try 8 or 16)
        all_translations = []
        print(f"Translating {len(all_pred_glosses)} samples in batches of {batch_size}...")
        
        # Loop through the data in batches
        for i in tqdm(range(0, len(all_pred_glosses), batch_size), desc=f"Translating {split}"):
            batch_glosses = all_pred_glosses[i : i + batch_size]
            batch_translations = translator.translate(batch_glosses)
            all_translations.extend(batch_translations)
            
        print("Translation complete.")
        
        # --- Calculate metrics ---
        print("Calculating metrics (BERTScore, METEOR)...")
        meteor_raw = []
        meteor_penalized = []
        
        for i in range(len(all_translations)):
            translation = all_translations[i]
            reference = all_ref_sentences[i]
            multiplier = all_penalty_multipliers[i]
            
            m_raw = _calculate_meteor(translation, reference)
            meteor_raw.append(m_raw)
            meteor_penalized.append(m_raw * multiplier)
            
            # Store for JSON output
            split_results['translations'].append({
                'ground_truth_glosses': dtw_predictions[i]['ground_truth'],
                'predicted_glosses': [
                    dtw_predictions[i]['predicted_subject'],
                    dtw_predictions[i]['predicted_object'],
                    dtw_predictions[i]['predicted_verb']
                ],
                'dtw_num_correct': dtw_predictions[i]['num_correct'],
                'penalty_multiplier': multiplier,
                'reference_sentence': reference,
                'translated_sentence': translation,
                'meteor_raw': m_raw,
                'meteor_penalized': m_raw * multiplier
            })

        # Calculate BERTScore in one batch
        P, R, F1 = bert_score_fn(
            all_translations, all_ref_sentences,
            lang='en', verbose=False, device=translator.device
        )
        
        bertscore_f1_raw = float(F1.mean())
        bertscore_f1_penalized = float(np.mean(F1.numpy() * all_penalty_multipliers))
        
        # --- Compile final metrics ---
        metrics = {}
        total = len(all_translations)
        metrics['bertscore_f1_raw'] = bertscore_f1_raw
        metrics['bertscore_f1_penalized'] = bertscore_f1_penalized
        metrics['meteor_raw'] = float(np.mean(meteor_raw))
        metrics['meteor_penalized'] = float(np.mean(meteor_penalized))
        metrics['avg_penalty_multiplier'] = float(np.mean(all_penalty_multipliers))
        metrics['dtw_all_correct_accuracy'] = counts_partial[3] / total
        metrics['none_correct_count'] = counts_partial[0]
        metrics['exactly_1_correct_count'] = counts_partial[1]
        metrics['exactly_2_correct_count'] = counts_partial[2]
        metrics['all_3_correct_count'] = counts_partial[3]
        
        split_results['metrics'] = metrics
        results['splits'][split] = split_results
        
        # --- Print Summary ---
        print(f"\n{split.upper()} RESULTS:")
        print(f"  DTW All Correct: {metrics['dtw_all_correct_accuracy']:.2%}")
        print(f"  Avg Penalty Multiplier: {metrics['avg_penalty_multiplier']:.3f}")
        print(f"  BERTScore F1 (Raw): {metrics['bertscore_f1_raw']:.4f}")
        print(f"  BERTScore F1 (Penalized): {metrics['bertscore_f1_penalized']:.4f}")
        print(f"  METEOR (Raw): {metrics['meteor_raw']:.4f}")
        print(f"  METEOR (Penalized): {metrics['meteor_penalized']:.4f}")
        
    return results
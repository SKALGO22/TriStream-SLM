import logging
from pathlib import Path
import random
from collections import Counter
from datasets import load_dataset
from tqdm import tqdm
import ftfy

# --- Configuration ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# --- Corpus Configuration ---
# We will use the 10B token sample of FineWeb as our source
DATASET_NAME = "HuggingFaceFW/fineweb"
DATASET_CONFIG = "sample-10BT" 

# --- Target Size ---
# The goal is a ~1.5B token corpus. We estimate this by character count for speed.
# A common rule of thumb is ~4 characters per token in English.
TARGET_TOKENS = 1_500_000_000
CHARS_PER_TOKEN_ESTIMATE = 4
TARGET_CHARS = TARGET_TOKENS * CHARS_PER_TOKEN_ESTIMATE

# --- Output Files ---
OUTPUT_DIR = Path("english_corpus")
OUTPUT_FILE_MERGED = OUTPUT_DIR / "english_merged_raw.txt" # Temporary file
OUTPUT_FILE_TRAIN = OUTPUT_DIR / "english_train.txt"
OUTPUT_FILE_VAL = OUTPUT_DIR / "english_val.txt"
OUTPUT_FILE_TEST = OUTPUT_DIR / "english_test.txt"

# --- Splitting Configuration ---
TRAIN_RATIO = 0.995
VAL_RATIO = 0.0025
# Test ratio is the remainder

RANDOM_SEED = 42

def clean_text(text):
    """Applies final light cleaning to the text."""
    # FineWeb is already well-cleaned, but ftfy can fix lingering Unicode issues.
    return ftfy.fix_text(text)

def calculate_and_log_statistics(lines, dataset_name):
    """Calculates and logs detailed statistics for a given list of sentences."""
    logging.info(f"\n{'='*25}\n📊 Statistics for {dataset_name}\n{'='*25}")
    
    if not lines:
        logging.warning("Dataset is empty. Cannot calculate statistics.")
        return

    num_sentences = len(lines)
    all_tokens = [token for line in lines for token in line.split()]
    num_tokens = len(all_tokens)
    vocab_size = len(set(all_tokens))
    avg_sentence_length = num_tokens / num_sentences if num_sentences > 0 else 0
    token_counts = Counter(all_tokens)
    top_20_tokens = token_counts.most_common(20)

    logging.info(f"  - Number of Sentences: {num_sentences:,}")
    logging.info(f"  - Number of Tokens:    {num_tokens:,}")
    logging.info(f"  - Vocabulary Size:     {vocab_size:,}")
    logging.info(f"  - Avg Sentence Length: {avg_sentence_length:.2f} tokens")
    
    logging.info("\n  --- Top 20 Most Frequent Tokens ---")
    for token, count in top_20_tokens:
        logging.info(f"    - {token:<15} | Count: {count:,}")
    logging.info(f"{'='*50}\n")

def prepare_corpus():
    """
    Main function to download, clean, and split the English corpus.
    """
    try:
        '''
        OUTPUT_DIR.mkdir(exist_ok=True)

        # --- 1. Download and Clean ---
        logging.info(f"Starting to stream '{DATASET_NAME}' ({DATASET_CONFIG} config)...")
        logging.info(f"Targeting ~{TARGET_TOKENS:,} tokens (approx. {TARGET_CHARS:,} characters).")
        
        dataset = load_dataset(DATASET_NAME, name=DATASET_CONFIG, split="train", streaming=True)
        
        char_count = 0
        doc_count = 0
        
        with open(OUTPUT_FILE_MERGED, 'w', encoding='utf-8') as f, \
             tqdm(total=TARGET_CHARS, unit="chars", desc="Downloading") as pbar:
            for example in dataset:
                doc = example['text']
                cleaned_doc = clean_text(doc)
                
                # Each document from FineWeb is a string. We'll treat newlines within it
                # as sentence boundaries and write them out line by line.
                lines_in_doc = cleaned_doc.strip().split('\n')
                for line in lines_in_doc:
                    if line: # Ensure we don't write empty lines
                        line_len = len(line)
                        f.write(line + '\n')
                        char_count += line_len
                        pbar.update(line_len)

                doc_count += 1
                if char_count >= TARGET_CHARS:
                    logging.info(f"\nTarget character count reached. Processed {doc_count:,} documents.")
                    break
        '''
        # --- 2. Read, Shuffle, and Split ---
        logging.info(f"Reading merged data from {OUTPUT_FILE_MERGED} for shuffling...")
        # This step requires enough RAM to hold the ~6 GB corpus.
        with open(OUTPUT_FILE_MERGED, 'r', encoding='utf-8') as f:
            all_lines = f.readlines()
            
        logging.info("Shuffling data...")
        random.seed(RANDOM_SEED)
        random.shuffle(all_lines)
        
        # --- 3. Save Splits and Report Stats ---
        total_lines = len(all_lines)
        logging.info(f"Total lines to split: {total_lines:,}")

        train_end_idx = int(total_lines * TRAIN_RATIO)
        val_end_idx = train_end_idx + int(total_lines * VAL_RATIO)

        train_data = [line.strip() for line in all_lines[:train_end_idx]]
        val_data = [line.strip() for line in all_lines[train_end_idx:val_end_idx]]
        test_data = [line.strip() for line in all_lines[val_end_idx:]]

        logging.info(f"Saving training set to {OUTPUT_FILE_TRAIN}...")
        with open(OUTPUT_FILE_TRAIN, 'w', encoding='utf-8') as f:
            f.write('\n'.join(train_data))
        calculate_and_log_statistics(train_data, f"Training Set ({TRAIN_RATIO:.1%})")

        logging.info(f"Saving validation set to {OUTPUT_FILE_VAL}...")
        with open(OUTPUT_FILE_VAL, 'w', encoding='utf-8') as f:
            f.write('\n'.join(val_data))
        calculate_and_log_statistics(val_data, f"Validation Set ({VAL_RATIO:.2%})")

        logging.info(f"Saving test set to {OUTPUT_FILE_TEST}...")
        with open(OUTPUT_FILE_TEST, 'w', encoding='utf-8') as f:
            f.write('\n'.join(test_data))
        calculate_and_log_statistics(test_data, "Test Set")

        # --- 4. Cleanup ---
        logging.info(f"Cleaning up temporary file: {OUTPUT_FILE_MERGED}")
        OUTPUT_FILE_MERGED.unlink()

        logging.info(f"✅ Process completed successfully! Corpus saved in '{OUTPUT_DIR}' directory.")

    except Exception as e:
        logging.error(f"An unexpected error occurred: {e}")

if __name__ == "__main__":
    prepare_corpus()
import logging
from pathlib import Path
import random
from collections import Counter
import math

# --- Configuration ---
# Set up basic logging to see the progress
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Define the input and output file paths relative to the script's location
INPUT_DIR_1 = Path("dogri_clean")
INPUT_FILE_1 = INPUT_DIR_1 / "dogri_all_clean.txt"

INPUT_DIR_2 = Path("dogri_additional_clean/code_mixed")
INPUT_FILE_2 = INPUT_DIR_2 / "dogri_all_additional_code_mixed_clean_with_iitb.txt"

OUTPUT_FILE_MERGED = Path("dogri.txt")
OUTPUT_FILE_TRAIN = Path("dogri_train.txt")
OUTPUT_FILE_VAL = Path("dogri_val.txt")
OUTPUT_FILE_TEST = Path("dogri_test.txt")

# Define split ratios
TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
# TEST_RATIO will be the remainder

# Seed for reproducible shuffling
RANDOM_SEED = 42

def calculate_and_log_statistics(lines, dataset_name):
    """Calculates and logs detailed statistics for a given list of sentences."""
    logging.info(f"\n{'='*25}\n📊 Statistics for {dataset_name}\n{'='*25}")
    
    if not lines:
        logging.warning("Dataset is empty. Cannot calculate statistics.")
        return

    num_sentences = len(lines)
    
    # Tokenize using simple whitespace splitting
    all_tokens = [token for line in lines for token in line.split()]
    num_tokens = len(all_tokens)
    
    # Vocabulary (unique tokens)
    vocab = set(all_tokens)
    vocab_size = len(vocab)
    
    # Sentence length
    sentence_lengths = [len(line.split()) for line in lines]
    avg_sentence_length = sum(sentence_lengths) / len(sentence_lengths) if sentence_lengths else 0

    # Token frequency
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


def merge_and_split():
    """
    Merges two text files, deduplicates, shuffles, splits, and reports statistics.
    """
    try:
        # --- 1. Read and Combine Input Files ---
        logging.info(f"Reading first input file: {INPUT_FILE_1}")
        with open(INPUT_FILE_1, 'r', encoding='utf-8') as f:
            lines_1 = f.readlines()
        logging.info(f"Found {len(lines_1):,} lines.")

        logging.info(f"Reading second input file: {INPUT_FILE_2}")
        with open(INPUT_FILE_2, 'r', encoding='utf-8') as f:
            lines_2 = f.readlines()
        logging.info(f"Found {len(lines_2):,} lines.")

        # --- 2. Merge, Clean, and Deduplicate ---
        logging.info("Merging files and removing duplicate lines...")
        combined_lines = [line.strip() for line in lines_1 + lines_2]
        unique_lines_set = {line for line in combined_lines if line}
        all_lines = list(unique_lines_set)
        
        total_unique_lines = len(all_lines)
        logging.info(f"Total unique lines after merging: {total_unique_lines:,}")

        # --- 3. Shuffle the Data ---
        logging.info(f"Shuffling data with random seed ({RANDOM_SEED})...")
        random.seed(RANDOM_SEED)
        random.shuffle(all_lines)

        # --- 4. Save the Final Merged File ---
        logging.info(f"Saving merged corpus to {OUTPUT_FILE_MERGED}...")
        with open(OUTPUT_FILE_MERGED, 'w', encoding='utf-8') as f:
            f.write('\n'.join(all_lines))
        
        # --- 5. Report stats for the complete dataset ---
        calculate_and_log_statistics(all_lines, "Final Merged Corpus (dogri.txt)")
            
        # --- 6. Split the Data ---
        logging.info(f"Splitting data into {TRAIN_RATIO:.0%} train, {VAL_RATIO:.0%} validation, and remaining test...")
        
        train_end_idx = int(total_unique_lines * TRAIN_RATIO)
        val_end_idx = train_end_idx + int(total_unique_lines * VAL_RATIO)
        
        train_data = all_lines[:train_end_idx]
        val_data = all_lines[train_end_idx:val_end_idx]
        test_data = all_lines[val_end_idx:]
        
        # --- 7. Save the Split Files and Report Statistics ---
        logging.info(f"Saving training set to {OUTPUT_FILE_TRAIN}...")
        with open(OUTPUT_FILE_TRAIN, 'w', encoding='utf-8') as f:
            f.write('\n'.join(train_data))
        calculate_and_log_statistics(train_data, "Training Set (dogri_train.txt)")
            
        logging.info(f"Saving validation set to {OUTPUT_FILE_VAL}...")
        with open(OUTPUT_FILE_VAL, 'w', encoding='utf-8') as f:
            f.write('\n'.join(val_data))
        calculate_and_log_statistics(val_data, "Validation Set (dogri_val.txt)")
            
        logging.info(f"Saving test set to {OUTPUT_FILE_TEST}...")
        with open(OUTPUT_FILE_TEST, 'w', encoding='utf-8') as f:
            f.write('\n'.join(test_data))
        calculate_and_log_statistics(test_data, "Test Set (dogri_test.txt)")
            
        logging.info("✅ Process completed successfully!")

    except FileNotFoundError as e:
        logging.error(f"Error: Input file not found - {e}. Please ensure the script is in the correct directory.")
    except Exception as e:
        logging.error(f"An unexpected error occurred: {e}")

if __name__ == "__main__":
    merge_and_split()
import logging
from pathlib import Path
import random
from tqdm import tqdm

# --- Configuration ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# --- Input Files ---
DOGRI_FILE = Path("Dogri/dogri_train.txt")
ENGLISH_FILE = Path("English/english_corpus/english_train.txt")
HINDI_FILE = Path("Hindi/hindi_corpus/hindi_train_cleaned.txt")

# --- Output File ---
OUTPUT_FILE = Path("train.txt")

# --- Sampling Configuration ---
# We will take 100% of Dogri and a 5% sample of English and Hindi.
# This balances the dataset size with the 3-hour training constraint.
ENGLISH_SAMPLE_PROB = 0.05  # 5%
HINDI_SAMPLE_PROB = 0.05    # 5%
RANDOM_SEED = 42

def count_lines(filepath):
    """Efficiently counts the total lines in a file for tqdm."""
    logging.info(f"Counting lines in {filepath}...")
    with open(filepath, 'r', encoding='utf-8') as f:
        lines = sum(1 for _ in f)
    logging.info(f"Found {lines:,} lines.")
    return lines

def prepare_data():
    """
    Samples from large text files and creates a combined train.txt for the tokenizer.
    """
    random.seed(RANDOM_SEED)
    
    # Keep track of how many lines we add from each language
    final_counts = {"Dogri": 0, "English": 0, "Hindi": 0}

    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f_out:
        # --- 1. Process Dogri (100%) ---
        logging.info(f"Processing 100% of Dogri from {DOGRI_FILE}...")
        if DOGRI_FILE.exists():
            with open(DOGRI_FILE, 'r', encoding='utf-8') as f_in:
                for line in tqdm(f_in, desc="Processing Dogri"):
                    line = line.strip()
                    if line:
                        f_out.write(line + '\n')
                        final_counts["Dogri"] += 1
        else:
            logging.warning(f"Dogri file not found at {DOGRI_FILE}. Skipping.")

        # --- 2. Sample English ---
        logging.info(f"Sampling {ENGLISH_SAMPLE_PROB:.0%} of English from {ENGLISH_FILE}...")
        if ENGLISH_FILE.exists():
            total_english_lines = count_lines(ENGLISH_FILE)
            with open(ENGLISH_FILE, 'r', encoding='utf-8') as f_in:
                for line in tqdm(f_in, total=total_english_lines, desc="Sampling English"):
                    if random.random() < ENGLISH_SAMPLE_PROB:
                        line = line.strip()
                        if line:
                            f_out.write(line + '\n')
                            final_counts["English"] += 1
        else:
            logging.warning(f"English file not found at {ENGLISH_FILE}. Skipping.")
        
        # --- 3. Sample Hindi ---
        logging.info(f"Sampling {HINDI_SAMPLE_PROB:.0%} of Hindi from {HINDI_FILE}...")
        if HINDI_FILE.exists():
            total_hindi_lines = count_lines(HINDI_FILE)
            with open(HINDI_FILE, 'r', encoding='utf-8') as f_in:
                for line in tqdm(f_in, total=total_hindi_lines, desc="Sampling Hindi"):
                    if random.random() < HINDI_SAMPLE_PROB:
                        line = line.strip()
                        if line:
                            f_out.write(line + '\n')
                            final_counts["Hindi"] += 1
        else:
            logging.warning(f"Hindi file not found at {HINDI_FILE}. Skipping.")

    logging.info(f"\n{'='*30}\n📊 Data Preparation Summary\n{'='*30}")
    logging.info(f"  - Dogri Lines:   {final_counts['Dogri']:,}")
    logging.info(f"  - English Lines: {final_counts['English']:,}")
    logging.info(f"  - Hindi Lines:   {final_counts['Hindi']:,}")
    total_lines = sum(final_counts.values())
    logging.info(f"  - Total Lines:   {total_lines:,}")
    logging.info(f"✅ Combined training data saved to: {OUTPUT_FILE}")

if __name__ == "__main__":
    prepare_data()
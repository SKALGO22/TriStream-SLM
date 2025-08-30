import logging
from pathlib import Path
import random
from tqdm import tqdm

# --- Configuration ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# --- Input File ---
# The large file you have already downloaded
INPUT_FILE = Path("english_corpus/english_merged_raw.txt")

# --- Output Files ---
OUTPUT_DIR = Path("english_corpus")
OUTPUT_FILE_TRAIN = OUTPUT_DIR / "english_train.txt"
OUTPUT_FILE_VAL = OUTPUT_DIR / "english_val.txt"
OUTPUT_FILE_TEST = OUTPUT_DIR / "english_test.txt"

# --- Splitting Configuration ---
TRAIN_RATIO = 0.995
VAL_RATIO = 0.0025
# Test ratio is the remainder (0.0025)

RANDOM_SEED = 42

def split_large_file():
    """
    Splits a large text file into train, validation, and test sets
    without loading the entire file into memory.
    """
    try:
        if not INPUT_FILE.exists():
            logging.error(f"Input file not found: {INPUT_FILE}")
            logging.error("Please make sure the file exists and the script is in the correct directory.")
            return

        OUTPUT_DIR.mkdir(exist_ok=True)
        random.seed(RANDOM_SEED)

        # --- Pass 1: Count total lines for the progress bar ---
        logging.info(f"First pass: Counting lines in {INPUT_FILE} to set up progress bar...")
        with open(INPUT_FILE, 'r', encoding='utf-8') as f:
            total_lines = sum(1 for _ in f)
        logging.info(f"Found {total_lines:,} total lines.")

        # --- Pass 2: Read line by line and split ---
        logging.info("Second pass: Reading file line by line and splitting...")
        
        # Statistics counters
        line_counts = {"train": 0, "val": 0, "test": 0}

        with open(INPUT_FILE, 'r', encoding='utf-8') as f_in, \
             open(OUTPUT_FILE_TRAIN, 'w', encoding='utf-8') as f_train, \
             open(OUTPUT_FILE_VAL, 'w', encoding='utf-8') as f_val, \
             open(OUTPUT_FILE_TEST, 'w', encoding='utf-8') as f_test, \
             tqdm(total=total_lines, unit="lines", desc="Splitting file") as pbar:

            for line in f_in:
                roll = random.random()
                
                # Assign the line to a split file
                if roll < TRAIN_RATIO:
                    f_train.write(line)
                    line_counts["train"] += 1
                elif roll < TRAIN_RATIO + VAL_RATIO:
                    f_val.write(line)
                    line_counts["val"] += 1
                else:
                    f_test.write(line)
                    line_counts["test"] += 1
                
                pbar.update(1)

        logging.info("\nSplitting process complete.")
        
        # --- Final Statistics Report ---
        logging.info(f"\n{'='*25}\n📊 Final Split Summary\n{'='*25}")
        logging.info(f"  - Training Set:   {line_counts['train']:,} lines saved to {OUTPUT_FILE_TRAIN}")
        logging.info(f"  - Validation Set: {line_counts['val']:,} lines saved to {OUTPUT_FILE_VAL}")
        logging.info(f"  - Test Set:       {line_counts['test']:,} lines saved to {OUTPUT_FILE_TEST}")
        logging.info(f"✅ Process completed successfully!")

    except Exception as e:
        logging.error(f"An unexpected error occurred: {e}")

if __name__ == "__main__":
    split_large_file()
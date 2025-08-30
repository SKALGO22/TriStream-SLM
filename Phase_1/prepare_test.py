import logging
from pathlib import Path
import random
from tqdm import tqdm

# --- Configuration ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# --- Input Files (your existing test sets) ---
DOGRI_TEST_FILE = Path("Dogri/dogri_test.txt")
ENGLISH_TEST_FILE = Path("English/english_corpus/english_test.txt")
HINDI_TEST_FILE = Path("Hindi/hindi_corpus/hindi_test.txt")

# --- Output File ---
OUTPUT_FILE = Path("test.txt")

# --- Sampling Configuration ---
# Take a fixed number of lines from the large-resource languages
# This number is chosen to be in the same ballpark as the total Dogri test set size.
TARGET_LINES_FROM_LARGE_LANGS = 50_000
RANDOM_SEED = 42

def sample_lines(filepath: Path, k: int):
    """
    Efficiently samples k random lines from a large file using Reservoir Sampling.
    """
    if not filepath.exists():
        logging.warning(f"File not found: {filepath}. Skipping.")
        return []
        
    logging.info(f"Sampling {k:,} lines from {filepath.name}...")
    random.seed(RANDOM_SEED)
    
    with open(filepath, 'r', encoding='utf-8') as f:
        reservoir = [line for _, line in zip(range(k), f)]
        
        # tqdm doesn't know the total size, so we'll just show progress
        for i, line in tqdm(enumerate(f, start=k), desc=f"Sampling {filepath.stem}"):
            j = random.randint(0, i)
            if j < k:
                reservoir[j] = line
                
    # Strip newline characters from the final sample
    return [line.strip() for line in reservoir]

def create_blended_test_file():
    """
    Creates a single, shuffled test.txt from the three language-specific test sets.
    """
    final_lines = []
    
    # --- 1. Add all of Dogri test data ---
    logging.info(f"Adding 100% of Dogri test data from {DOGRI_TEST_FILE}...")
    if DOGRI_TEST_FILE.exists():
        with open(DOGRI_TEST_FILE, 'r', encoding='utf-8') as f:
            dogri_lines = [line.strip() for line in f if line.strip()]
            final_lines.extend(dogri_lines)
    else:
        logging.warning(f"Dogri test file not found. Skipping.")

    # --- 2. Sample from English and Hindi test data ---
    english_sample = sample_lines(ENGLISH_TEST_FILE, TARGET_LINES_FROM_LARGE_LANGS)
    final_lines.extend(english_sample)
    
    hindi_sample = sample_lines(HINDI_TEST_FILE, TARGET_LINES_FROM_LARGE_LANGS)
    final_lines.extend(hindi_sample)

    # --- 3. Shuffle and save the combined dataset ---
    logging.info(f"Shuffling the combined {len(final_lines):,} lines...")
    random.shuffle(final_lines)
    
    logging.info(f"Saving the final blended test set to {OUTPUT_FILE}...")
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        f.write('\n'.join(final_lines))

    # --- 4. Final Summary ---
    logging.info(f"\n{'='*30}\n📊 Blended Test Set Summary\n{'='*30}")
    logging.info(f"  - Dogri Lines:   {len(dogri_lines):,}")
    logging.info(f"  - English Lines: {len(english_sample):,}")
    logging.info(f"  - Hindi Lines:   {len(hindi_sample):,}")
    logging.info(f"  - Total Lines:   {len(final_lines):,}")
    logging.info(f"✅ Blended test file saved to: {OUTPUT_FILE}")

if __name__ == "__main__":
    create_blended_test_file()
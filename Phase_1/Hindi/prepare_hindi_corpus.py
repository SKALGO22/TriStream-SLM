import logging
from pathlib import Path
import random
from datasets import load_dataset
from tqdm import tqdm
import ftfy

# --- Configuration ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# --- Corpus Configuration ---
DATASET_NAME = "HuggingFaceFW/fineweb-2"
DATASET_SUBSET = "hin_Deva"  # Hindi in Devanagari script
DATASET_SPLIT = "train"

# --- Target Size (for Hindi) ---
TARGET_TOKENS = 1_200_000_000
CHARS_PER_TOKEN_ESTIMATE = 3  # A more accurate estimate for Hindi
TARGET_CHARS = TARGET_TOKENS * CHARS_PER_TOKEN_ESTIMATE

# --- Output Files ---
OUTPUT_DIR = Path("hindi_corpus")
OUTPUT_FILE_TRAIN = OUTPUT_DIR / "hindi_train.txt"
OUTPUT_FILE_VAL = OUTPUT_DIR / "hindi_val.txt"
OUTPUT_FILE_TEST = OUTPUT_DIR / "hindi_test.txt"

# --- Splitting Configuration ---
TRAIN_RATIO = 0.995
VAL_RATIO = 0.0025
# Test ratio is the remainder

RANDOM_SEED = 42

def prepare_corpus_low_memory():
    """
    Streams, minimally cleans, and splits the Hindi corpus in a single pass.
    """
    try:
        OUTPUT_DIR.mkdir(exist_ok=True)
        random.seed(RANDOM_SEED)

        logging.info(f"Streaming '{DATASET_NAME}' (Subset: {DATASET_SUBSET}) and splitting on the fly.")
        logging.info(f"Targeting ~{TARGET_TOKENS:,} tokens (approx. {TARGET_CHARS:,} characters).")
        
        dataset = load_dataset(
            DATASET_NAME,
            name=DATASET_SUBSET,
            split=DATASET_SPLIT,
            streaming=True
        )
        
        # Statistics Counters
        stats = {
            "train": {"lines": 0, "tokens": 0},
            "val": {"lines": 0, "tokens": 0},
            "test": {"lines": 0, "tokens": 0},
        }
        total_char_count = 0

        # Open all output files at once
        with open(OUTPUT_FILE_TRAIN, 'w', encoding='utf-8') as f_train, \
             open(OUTPUT_FILE_VAL, 'w', encoding='utf-8') as f_val, \
             open(OUTPUT_FILE_TEST, 'w', encoding='utf-8') as f_test, \
             tqdm(total=TARGET_CHARS, unit="chars", desc="Processing") as pbar:

            for example in dataset:
                # Apply minimal cleaning to fix any potential Unicode errors
                cleaned_text = ftfy.fix_text(example['text'])
                
                lines_in_doc = cleaned_text.strip().split('\n')
                
                for line in lines_in_doc:
                    line = line.strip()
                    if not line:
                        continue

                    roll = random.random()
                    num_tokens = len(line.split()) # Simple whitespace tokenization for stats

                    if roll < TRAIN_RATIO:
                        f_train.write(line + '\n')
                        stats["train"]["lines"] += 1
                        stats["train"]["tokens"] += num_tokens
                    elif roll < TRAIN_RATIO + VAL_RATIO:
                        f_val.write(line + '\n')
                        stats["val"]["lines"] += 1
                        stats["val"]["tokens"] += num_tokens
                    else:
                        f_test.write(line + '\n')
                        stats["test"]["lines"] += 1
                        stats["test"]["tokens"] += num_tokens

                    line_len = len(line)
                    total_char_count += line_len
                    pbar.update(line_len)
                    
                    if total_char_count >= TARGET_CHARS:
                        break
                
                if total_char_count >= TARGET_CHARS:
                    break
        
        logging.info("\nTarget character count reached. Download and split complete.")

        # Final Statistics Report
        logging.info(f"\n{'='*30}\n📊 Final Corpus Statistics\n{'='*30}")
        for split, data in stats.items():
            logging.info(f"  --- {split.upper()} Set ---")
            logging.info(f"    - Saved to: {OUTPUT_DIR / f'hindi_{split}.txt'}")
            logging.info(f"    - Total Lines: {data['lines']:,}")
            logging.info(f"    - Total Tokens (whitespace): {data['tokens']:,}")
        
        total_tokens_final = sum(s['tokens'] for s in stats.values())
        logging.info(f"\nTotal estimated tokens in final corpus: {total_tokens_final:,}")
        logging.info(f"✅ Process completed! Corpus saved in '{OUTPUT_DIR}' directory.")

    except Exception as e:
        logging.error(f"An unexpected error occurred: {e}")

if __name__ == "__main__":
    prepare_corpus_low_memory()
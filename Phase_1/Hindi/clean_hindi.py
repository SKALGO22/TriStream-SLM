import logging
from pathlib import Path
from tqdm import tqdm
import re

# --- Configuration ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# --- Input and Output Files ---
INPUT_FILE = Path("hindi_corpus/hindi_train.txt")
OUTPUT_FILE = Path("hindi_corpus/hindi_train_cleaned.txt")

# --- Cleaning Heuristics ---
# If a line has >80% Latin characters AND contains one of these keywords, it will be removed.
LATIN_CHAR_THRESHOLD = 0.8
AD_KEYWORDS = {
    "sale", "offer", "shop", "buy", "free", "shipping", "limited", "deal",
    "discount", "online", "click", "visit", "subscribe", "download", "winner",
    "congratulations", "prize", "win", "cash", "loan"
}

# Pre-compiled regex to find Latin characters (a-z, A-Z)
LATIN_REGEX = re.compile(r'[a-zA-Z]')

def is_advertisement(line: str) -> bool:
    """
    Determines if a line is likely an English advertisement.
    """
    line_len = len(line)
    if line_len < 15:  # Skip very short lines
        return False

    # 1. Check for a high ratio of Latin characters
    latin_chars = LATIN_REGEX.findall(line)
    latin_ratio = len(latin_chars) / line_len
    
    if latin_ratio > LATIN_CHAR_THRESHOLD:
        # 2. If the ratio is high, check for ad-related keywords
        line_lower = line.lower()
        if any(keyword in line_lower for keyword in AD_KEYWORDS):
            return True
            
    return False

def clean_file():
    """
    Reads the input file line by line, removes ads, and writes to the output file.
    """
    if not INPUT_FILE.exists():
        logging.error(f"Input file not found: {INPUT_FILE}")
        return

    logging.info(f"Starting cleaning process for {INPUT_FILE}...")
    
    # First pass to count total lines for the progress bar
    logging.info("Counting total lines for progress bar...")
    with open(INPUT_FILE, 'r', encoding='utf-8') as f:
        total_lines = sum(1 for _ in f)
    
    lines_kept = 0
    lines_removed = 0

    # Second pass to clean and write
    logging.info("Cleaning file and writing to output...")
    with open(INPUT_FILE, 'r', encoding='utf-8') as f_in, \
         open(OUTPUT_FILE, 'w', encoding='utf-8') as f_out, \
         tqdm(total=total_lines, unit="lines", desc="Cleaning Hindi Corpus") as pbar:
        
        for line in f_in:
            if is_advertisement(line):
                lines_removed += 1
            else:
                f_out.write(line)
                lines_kept += 1
            pbar.update(1)

    logging.info(f"\n{'='*25}\n🧹 Cleaning Summary\n{'='*25}")
    logging.info(f"  - Lines Kept:    {lines_kept:,}")
    logging.info(f"  - Lines Removed: {lines_removed:,}")
    logging.info(f"✅ Cleaned file saved to: {OUTPUT_FILE}")
    logging.info("\nIMPORTANT: Remember to update 'prepare_tokenizer_data.py' to use this new cleaned file!")

if __name__ == "__main__":
    clean_file()
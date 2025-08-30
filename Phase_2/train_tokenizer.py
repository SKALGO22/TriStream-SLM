import logging
import sentencepiece as spm
from pathlib import Path

# --- Configuration ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# The input file created by the previous script
INPUT_FILE = Path("train.txt")

# --- Tokenizer Training Parameters ---
MODEL_PREFIX = "multilingual_tokenizer"
VOCAB_SIZE = 64_000
NUM_THREADS = 40
MODEL_TYPE = "bpe"

# Define special tokens, EXCLUDING <unk>
CONTROL_SYMBOLS = "<s>,</s>,<pad>" # <-- CORRECTED
USER_DEFINED_SYMBOLS = "<|start_header_id|>,<|end_header_id|>,<|eot_id|>,<|reserved_special_token_0|>"

def train_tokenizer():
    """Trains a SentencePiece tokenizer using the prepared data."""
    if not INPUT_FILE.exists():
        logging.error(f"Input file not found: {INPUT_FILE}")
        logging.error("Please run the 'prepare_tokenizer_data.py' script first.")
        return

    logging.info(f"Starting SentencePiece tokenizer training...")
    logging.info(f"  - Input data: {INPUT_FILE}")
    logging.info(f"  - Vocab size: {VOCAB_SIZE:,}")
    logging.info(f"  - CPU threads: {NUM_THREADS}")

    # Construct the training command as a single string
    spm_command = (
        f"--input={INPUT_FILE} "
        f"--model_prefix={MODEL_PREFIX} "
        f"--vocab_size={VOCAB_SIZE} "
        f"--num_threads={NUM_THREADS} "
        f"--model_type={MODEL_TYPE} "
        f"--character_coverage=1.0 "
        f"--train_extremely_large_corpus=true "
        f"--control_symbols={CONTROL_SYMBOLS} "
        f"--user_defined_symbols={USER_DEFINED_SYMBOLS}"
    )

    try:
        # Train the model
        spm.SentencePieceTrainer.train(spm_command)
        logging.info(f"✅ Tokenizer training complete!")
        logging.info(f"Model saved as '{MODEL_PREFIX}.model'")
        logging.info(f"Vocabulary saved as '{MODEL_PREFIX}.vocab'")
        
        # Test the trained tokenizer
        test_tokenizer()

    except Exception as e:
        logging.error(f"An error occurred during tokenizer training: {e}")

def test_tokenizer():
    """Loads the trained tokenizer and demonstrates its usage."""
    logging.info("\n--- Testing the trained tokenizer ---")
    
    model_file = Path(f"{MODEL_PREFIX}.model")
    if not model_file.exists():
        logging.error("Trained model file not found!")
        return
        
    sp = spm.SentencePieceProcessor(model_file=str(model_file))

    logging.info(f"Vocabulary size: {sp.vocab_size()}")
    
    # Example sentences
    sentences = [
        "This is a test of the English tokenizer.",
        "यह हिंदी टोकनाइज़र का परीक्षण है।",
        "एह् डोगरी टोकनाइजर दा परीक्षण ऐ।",
        "A mixed-language sentence with हिंदी and Dogri."
    ]
    
    for text in sentences:
        encoded = sp.encode_as_pieces(text)
        decoded = sp.decode_pieces(encoded)
        logging.info(f"\nOriginal:  {text}")
        logging.info(f"Encoded:   {' '.join(encoded)}")
        logging.info(f"Decoded:   {decoded}")
        
if __name__ == "__main__":
    train_tokenizer()
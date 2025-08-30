import logging
from pathlib import Path
import sentencepiece as spm
import matplotlib.pyplot as plt
import numpy as np

# --- Configuration ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
MODEL_FILE = Path("multilingual_tokenizer.model")
USER_DEFINED_SYMBOLS = {
    "<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>", 
    "<|reserved_special_token_0|>"
}

def analyze_tokenizer():
    """
    Loads a trained SentencePiece model and prints detailed statistics and analysis.
    """
    if not MODEL_FILE.exists():
        logging.error(f"Model file not found: {MODEL_FILE}")
        return

    logging.info(f"Loading tokenizer model from: {MODEL_FILE}")
    sp = spm.SentencePieceProcessor(model_file=str(MODEL_FILE))

    # --- 1. Basic Information ---
    print("\n" + "="*30)
    print("📊 TOKENIZER GENERAL INFO")
    print("="*30)
    print(f"  - Vocabulary Size: {sp.vocab_size():,}")
    print(f"  - Model Type: BPE (as configured during training)")
    print("\n--- Special Token IDs ---")
    print(f"  - Unknown (<unk>): {sp.unk_id()}")
    print(f"  - Beginning of Sentence (<s>): {sp.bos_id()}")
    print(f"  - End of Sentence (</s>): {sp.eos_id()}")
    print(f"  - Padding (<pad>): {sp.pad_id()}")

    # --- 2. Vocabulary Composition Analysis ---
    print("\n" + "="*30)
    print("🧩 VOCABULARY COMPOSITION")
    print("="*30)
    
    single_char_count = 0
    user_symbol_count = 0
    subword_count = 0
    token_lengths = []

    for i in range(sp.vocab_size()):
        piece = sp.id_to_piece(i)
        token_lengths.append(len(piece))
        
        if piece in USER_DEFINED_SYMBOLS or piece in {"<s>", "</s>", "<pad>"}:
            user_symbol_count += 1
        elif len(piece) == 1 and not piece == "<unk>": # Single characters (excluding <unk>)
            single_char_count += 1
        elif len(piece) > 1:
            subword_count += 1
            
    print(f"  - Single-Character Tokens: {single_char_count:,}")
    print(f"  - Multi-Character Subwords: {subword_count:,}")
    print(f"  - Control & User-Defined Symbols: {user_symbol_count:,}")

    # --- 3. Token Length Distribution ---
    print("\n" + "="*30)
    print("📏 TOKEN LENGTH ANALYSIS")
    print("="*30)
    avg_len = np.mean(token_lengths)
    max_len = np.max(token_lengths)
    print(f"  - Average Token Length: {avg_len:.2f} characters")
    print(f"  - Longest Token Length: {max_len} characters")

    # Plotting the distribution
    plt.figure(figsize=(12, 6))
    plt.hist(token_lengths, bins=range(1, max_len + 2), align='left', rwidth=0.8)
    plt.title('Distribution of Token Lengths in Vocabulary')
    plt.xlabel('Token Length (characters)')
    plt.ylabel('Number of Tokens')
    plt.xticks(range(1, max_len + 1))
    plt.grid(axis='y', alpha=0.75)
    chart_path = "token_length_distribution.png"
    plt.savefig(chart_path)
    print(f"  - Distribution chart saved to: {chart_path}")

    # --- 4. Performance on Sample Text ---
    print("\n" + "="*30)
    print("⚡ PERFORMANCE & COMPRESSION")
    print("="*30)
    
    samples = {
        "English": "This demonstrates the tokenizer's performance on a standard English sentence.",
        "Hindi": "यह हिंदी टोकनाइज़र के प्रदर्शन का परीक्षण है।",
        "Dogri": "एह् डोगरी टोकनाइजर दा परीक्षण ऐ।",
    }
    
    for lang, text in samples.items():
        tokens = sp.encode(text)
        pieces = sp.encode_as_pieces(text)
        num_tokens = len(tokens)
        num_chars = len(text)
        compression_ratio = num_chars / num_tokens if num_tokens > 0 else 0
        
        print(f"\n--- Language: {lang} ---")
        print(f"  - Original ({num_chars} chars): '{text}'")
        print(f"  - Encoded ({num_tokens} tokens): {pieces}")
        print(f"  - Compression Ratio: {compression_ratio:.2f} (chars per token)")

if __name__ == "__main__":
    analyze_tokenizer()
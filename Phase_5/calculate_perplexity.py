import torch
import math
import argparse
from pathlib import Path
from tqdm import tqdm

from transformers import (
    DeepseekV2ForCausalLM,
    PreTrainedTokenizerFast,
)

def calculate_perplexity(args):
    """
    Calculates the perplexity of a model checkpoint on a given validation set.
    """
    print("--- Setting up environment and model ---")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    try:
        tokenizer = PreTrainedTokenizerFast(tokenizer_file=args.tokenizer_path)
        if tokenizer.pad_token is None:
            tokenizer.add_special_tokens({'pad_token': '</s>'})
            
        model = DeepseekV2ForCausalLM.from_pretrained(args.checkpoint_path).to(device)
        model.eval()  # Set the model to evaluation mode
    except Exception as e:
        print(f"Error loading model or tokenizer: {e}")
        return

    # --- Prepare validation data ---
    val_files = {
        "dogri": "Datasets/dogri_corpus/dogri_val.txt",
        "english": "Datasets/english_corpus/english_val.txt",
        "hindi": "Datasets/hindi_corpus/hindi_val_cleaned.txt",
    }
    
    print("\n--- Processing validation files ---")
    all_token_ids = []
    for lang, path in val_files.items():
        if not Path(path).exists():
            print(f"Warning: Validation file not found for {lang} at {path}. Skipping.")
            continue
        print(f"Reading and tokenizing {lang} validation data...")
        with open(path, 'r', encoding='utf-8') as f:
            text = f.read()
            # A single encode call is faster than line-by-line for validation sets
            all_token_ids.extend(tokenizer.encode(text))

    if not all_token_ids:
        print("Error: No validation data found. Cannot calculate perplexity.")
        return

    print(f"\nTotal tokens in validation set: {len(all_token_ids):,}")
    
    # --- Calculate Perplexity ---
    total_loss = 0
    total_tokens_evaluated = 0
    
    print("\n--- Calculating loss over the validation set ---")
    with torch.no_grad():
        for i in tqdm(range(0, len(all_token_ids) - args.block_size, args.stride), desc="Evaluating"):
            start_i = i
            end_i = start_i + args.block_size
            
            # Create input and labels for the current chunk
            input_ids = torch.tensor(all_token_ids[start_i:end_i]).unsqueeze(0).to(device)
            labels = input_ids.clone()
            
            # Perform a forward pass to get the loss
            outputs = model(input_ids, labels=labels)
            loss = outputs.loss
            
            # The loss is the average loss for the batch. To get total loss,
            # we multiply by the number of tokens in that batch.
            total_loss += loss.item() * input_ids.size(1)
            total_tokens_evaluated += input_ids.size(1)

    if total_tokens_evaluated == 0:
        print("Error: No tokens were evaluated.")
        return

    # Calculate final average loss and perplexity
    average_loss = total_loss / total_tokens_evaluated
    perplexity = math.exp(average_loss)

    print("\n" + "="*30)
    print("📊 EVALUATION RESULTS")
    print("="*30)
    print(f"  - Checkpoint: {args.checkpoint_path}")
    print(f"  - Average Loss: {average_loss:.4f}")
    print(f"  - Perplexity: {perplexity:.4f}")
    print("="*30)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Calculate perplexity for a model checkpoint.")
    
    parser.add_argument(
        "--checkpoint_path",
        type=str,
        required=True,
        help="Path to the model checkpoint directory (e.g., './deepseek-v2-multilingual-116m/checkpoint-2000')."
    )
    parser.add_argument(
        "--tokenizer_path",
        type=str,
        default="./tokenizer.json",
        help="Path to the tokenizer.json file."
    )
    parser.add_argument(
        "--block_size",
        type=int,
        default=2048,
        help="The sequence length to use for evaluation."
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=512,
        help="The stride to use when sliding the window over the text."
    )

    args = parser.parse_args()
    calculate_perplexity(args)

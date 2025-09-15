import torch
from pathlib import Path
import argparse

from transformers import (
    DeepseekV2ForCausalLM,
    PreTrainedTokenizerFast,
)

def generate_text(args):
    """
    Loads a model from a checkpoint and generates text based on a prompt.
    """
    print("--- Setting up environment ---")
    # Automatically select GPU if available
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # --- 1. Load Tokenizer and Model ---
    try:
        print(f"Loading tokenizer from: {args.tokenizer_path}")
        tokenizer = PreTrainedTokenizerFast(tokenizer_file=args.tokenizer_path)
        
        print(f"Loading model from checkpoint: {args.checkpoint_path}")
        # Load the model in bfloat16 for efficiency on RTX 3000+ GPUs
        model = DeepseekV2ForCausalLM.from_pretrained(
            args.checkpoint_path,
            torch_dtype=torch.bfloat16
        )
        model.to(device)
        model.eval() # Set the model to evaluation mode
        
    except Exception as e:
        print(f"Error loading model or tokenizer: {e}")
        return

    # --- 2. Prepare Input ---
    prompt = args.prompt
    print(f"\n--- Prompt --- \n{prompt}")
    
    # The tokenizer needs to know to add a beginning-of-sentence token
    # for generation tasks.
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=True).to(device)

    # --- THE FIX: DeepSeek V2 does not use token_type_ids. We remove it from the
    # input dictionary before passing it to the model to prevent the ValueError.
    if 'token_type_ids' in inputs:
        del inputs['token_type_ids']

    # --- 3. Generate Text ---
    print("\n--- Generating... ---")
    with torch.no_grad():
        # Use the model's generate function
        output_tokens = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            do_sample=True, # Use sampling for more creative outputs
            pad_token_id=tokenizer.eos_token_id # Important for open-ended generation
        )

    # --- 4. Decode and Print Output ---
    generated_text = tokenizer.decode(output_tokens[0], skip_special_tokens=True)
    
    print("\n--- Generated Text ---")
    print(generated_text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run inference on a pre-trained DeepSeek V2 model checkpoint.")
    
    parser.add_argument(
        "--checkpoint_path",
        type=str,
        required=True,
        help="Path to the model checkpoint directory (e.g., './deepseek-v2-multilingual-116m/checkpoint-2000')."
    )
    parser.add_argument(
        "--prompt",
        type=str,
        required=True,
        help="The initial text prompt to generate from."
    )
    parser.add_argument(
        "--tokenizer_path",
        type=str,
        default="./tokenizer.json",
        help="Path to the tokenizer.json file."
    )
    parser.add_argument("--max_new_tokens", type=int, default=100, help="Maximum number of new tokens to generate.")
    parser.add_argument("--temperature", type=float, default=0.7, help="Controls randomness. Lower is more deterministic.")
    parser.add_argument("--top_k", type=int, default=50, help="Sample from the top K most likely tokens.")
    parser.add_argument("--top_p", type=float, default=0.95, help="Sample from tokens comprising the top P probability mass (nucleus sampling).")

    args = parser.parse_args()
    generate_text(args)


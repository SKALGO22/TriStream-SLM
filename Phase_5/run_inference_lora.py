import torch
from pathlib import Path
import argparse

from transformers import (
    DeepseekV2ForCausalLM,
    PreTrainedTokenizerFast,
)
from peft import PeftModel

def post_process_response(text: str) -> str:
    """
    Cleans the raw model output for the specific fine-tuning tasks.
    """
    # Clean up whitespace and get the first word
    cleaned_text = text.strip()
    first_word = cleaned_text.split()[0] if cleaned_text else ""

    # For the semantic search task, if the first word is Yes/No, return it.
    if first_word.lower().rstrip(".,") in ["yes", "no"]:
        return first_word.capitalize()
    
    # Otherwise, return the full cleaned text (for the word order task)
    return cleaned_text

def generate_text_lora(args):
    """
    Loads a pre-trained model, applies LoRA adapters, and generates text.
    """
    print("--- Setting up environment ---")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    try:
        print(f"Loading tokenizer from: {args.tokenizer_path}")
        tokenizer = PreTrainedTokenizerFast(tokenizer_file=args.tokenizer_path)
        if tokenizer.pad_token is None: tokenizer.pad_token = "</s>"
        if tokenizer.eos_token is None: tokenizer.eos_token = "</s>"
        
        print(f"Loading base pre-trained model from: {args.base_model_path}")
        model = DeepseekV2ForCausalLM.from_pretrained(
            args.base_model_path,
            torch_dtype=torch.bfloat16
        )
        
        print(f"Applying fine-tuned LoRA adapters from: {args.lora_adapter_path}")
        model = PeftModel.from_pretrained(model, args.lora_adapter_path)
        
        print("Merging LoRA adapters into the base model...")
        model = model.merge_and_unload()
        
        model.to(device)
        model.eval()
        
    except Exception as e:
        print(f"Error loading model or tokenizer: {e}")
        return

    prompt = args.prompt
    
    if "unscramble" in prompt.lower():
         system_prompt = "You are an expert in grammar and syntax."
    else:
        system_prompt = "You are a cross-lingual semantic search expert. Respond with only 'Yes' or 'No'."

    input_text = (
        f"<|system|>\n{system_prompt}{tokenizer.eos_token}\n"
        f"<|user|>\n{prompt}{tokenizer.eos_token}\n"
        f"<|assistant|>\n"
    )
    
    print(f"\n--- Formatted Prompt --- \n{input_text}")
    
    inputs = tokenizer(input_text, return_tensors="pt").to(device)

    if 'token_type_ids' in inputs:
        del inputs['token_type_ids']

    print("\n--- Generating... ---")
    with torch.no_grad():
        output_tokens = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            temperature=0.1,
            repetition_penalty=1.2,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id
        )

    response_tokens = output_tokens[0][inputs.input_ids.shape[-1]:]
    raw_response = tokenizer.decode(response_tokens, skip_special_tokens=True)
    
    # --- FINAL FIX: Post-process the raw output ---
    final_response = post_process_response(raw_response)
    
    print("\n--- Model Response ---")
    print(final_response)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run inference on a fine-tuned model with LoRA adapters.")
    
    parser.add_argument("--base_model_path", type=str, required=True)
    parser.add_argument("--lora_adapter_path", type=str, required=True)
    parser.add_argument("--prompt", type=str, required=True)
    parser.add_argument("--tokenizer_path", type=str, default="./tokenizer.json")
    parser.add_argument("--max_new_tokens", type=int)

    args = parser.parse_args()
    generate_text_lora(args)


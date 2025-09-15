import torch
from transformers import DeepseekV2ForCausalLM, PreTrainedTokenizerFast
import argparse

def inspect_model(checkpoint_path):
    """
    Loads a model from a checkpoint and prints the names of its modules
    to help identify the correct target_modules for LoRA.
    """
    print(f"--- Inspecting model architecture from: {checkpoint_path} ---")

    try:
        # We don't need the tokenizer for this, just the model
        model = DeepseekV2ForCausalLM.from_pretrained(
            checkpoint_path,
            torch_dtype=torch.bfloat16 # Use bfloat16 to load faster
        )
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    print("\n--- Potential Targetable Module Names for LoRA ---")
    print("Look for the names of the query, key, and value projection layers within the attention blocks.")
    print("Common names are 'q_proj', 'k_proj', 'v_proj', 'qkv_proj', or similar.\n")

    # Iterate through all named modules in the model
    found_modules = set()
    for name, module in model.named_modules():
        # We are interested in the Linear layers within the self-attention blocks
        if "self_attn" in name and isinstance(module, torch.nn.Linear):
            # We only need the last part of the name (e.g., 'q_proj')
            layer_name = name.split('.')[-1]
            found_modules.add(layer_name)

    if found_modules:
        print("Found the following potential target modules:")
        for name in sorted(list(found_modules)):
            print(f"- {name}")
    else:
        print("Could not automatically find potential target modules.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inspect a model's architecture to find LoRA target modules.")
    parser.add_argument(
        "--checkpoint_path",
        type=str,
        required=True,
        help="Path to the model checkpoint directory (e.g., './deepseek-v2-multilingual-116m/checkpoint-46000')."
    )
    args = parser.parse_args()
    inspect_model(args.checkpoint_path)

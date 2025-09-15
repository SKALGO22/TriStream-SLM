import os
import torch
from pathlib import Path
import argparse

from datasets import load_dataset, concatenate_datasets
from transformers import (
    DeepseekV2ForCausalLM,
    PreTrainedTokenizerFast,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model
from trl import SFTTrainer, SFTConfig

def run_finetuning(args):
    """
    Loads a pre-trained checkpoint and fine-tunes it on reasoning tasks
    using SFTTrainer, SFTConfig, and PEFT (LoRA) with stable hyperparameters.
    """
    global tokenizer
    
    print(f"Loading base model from checkpoint: {args.checkpoint_path}")
    print(f"Loading tokenizer from: {args.tokenizer_path}")

    tokenizer = PreTrainedTokenizerFast(tokenizer_file=args.tokenizer_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = "</s>"
    if tokenizer.eos_token is None:
        tokenizer.eos_token = "</s>"
    tokenizer.chat_template = "{% for message in messages %}{% if message['role'] == 'user' %}{{ '<|user|>\n' + message['content'] + eos_token }}\n{% elif message['role'] == 'system' %}{{ '<|system|>\n' + message['content'] + eos_token }}\n{% elif message['role'] == 'assistant' %}{{ '<|assistant|>\n'  + message['content'] + eos_token }}\n{% endif %}{% if loop.last and add_generation_prompt %}{{ '<|assistant|>' }}{% endif %}{% endfor %}"

    model = DeepseekV2ForCausalLM.from_pretrained(
        args.checkpoint_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    
    print(f"Model loaded. Total parameters: {model.num_parameters() / 1_000_000:.2f}M")

    peft_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj",
        ]
    )
    
    print("Applying LoRA adapters to the model...")
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    print("Loading and combining fine-tuning datasets...")
    dataset_paths = [
        args.task1_eng, args.task1_hin, args.task1_dog, args.task2_eng_hin
    ]
    all_datasets = [load_dataset("json", data_files=str(p), split="train") for p in dataset_paths]
    
    combined_dataset = concatenate_datasets(all_datasets).shuffle(seed=42)
    print(f"Combined dataset has {len(combined_dataset)} samples.")

    # --- Configure Training with SFTConfig (Stable Settings) ---
    output_dir = f"./finetuned-checkpoint-stable-{Path(args.checkpoint_path).name}"
    training_args = SFTConfig(
        output_dir=output_dir,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        
        # THE DEFINITIVE FIX: Use a much lower, more stable learning rate for fine-tuning.
        learning_rate=2e-5, # Reduced by 10x from the aggressive 2e-4
        
        num_train_epochs=3,
        logging_steps=10,
        save_strategy="epoch",
        bf16=True,
        report_to="wandb",
        run_name=f"finetune-stable-{Path(args.checkpoint_path).name}",
        dataset_text_field="messages",
        max_length=512,
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=combined_dataset,
        peft_config=peft_config,
        processing_class=tokenizer,
    )

    print("Starting supervised fine-tuning with stable settings...")
    trainer.train()

    final_save_path = f"./finetuned-model-stable-{Path(args.checkpoint_path).name}"
    print(f"Fine-tuning complete. Saving final LoRA adapters to {final_save_path}")
    trainer.save_model(final_save_path)
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune a pre-trained model on reasoning tasks.")
    
    parser.add_argument("--checkpoint_path", type=str, required=True)
    parser.add_argument("--tokenizer_path", type=str, default="./tokenizer.json")
    parser.add_argument("--task1_eng", type=str, default="./finetune_data/task1_word_order_english.jsonl")
    parser.add_argument("--task1_hin", type=str, default="./finetune_data/task1_word_order_hindi.jsonl")
    parser.add_argument("--task1_dog", type=str, default="./finetune_data/task1_word_order_dogri.jsonl")
    parser.add_argument("--task2_eng_hin", type=str, default="./finetune_data/task2_semantic_search_eng_hin.jsonl")

    args = parser.parse_args()
    run_finetuning(args)


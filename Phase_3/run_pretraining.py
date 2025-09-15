import os
import math
from pathlib import Path

from transformers import (
    DeepseekV2ForCausalLM,
    PreTrainedTokenizerFast,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
)

# Custom imports
from config import get_model_config
from dataset import MultilingualIterableDataset

# --- NEW: Custom metrics function to ensure perplexity is calculated ---
def compute_metrics(eval_preds):
    """
    Computes perplexity from the evaluation loss.
    The Trainer calculates the loss automatically; just need to exponentiate it.
    """
    # The 'loss' is automatically passed in the metrics dictionary by the Trainer
    loss = eval_preds.metrics.get("eval_loss")
    if loss is not None:
        perplexity = math.exp(loss)
        return {"perplexity": perplexity}
    return {}

def run_pretraining():
    # --- 1. Setup Environment ---
    os.environ["WANDB_PROJECT"] = "deepseek_multilingual_pretrain"
    # The CUDA_VISIBLE_DEVICES will be set EXTERNALLY by the launch command.
    
    # --- 2. Load Your Tokenizer ---
    tokenizer_path = "./tokenizer.json"
    print(f"Loading tokenizer from: {tokenizer_path}")
    tokenizer = PreTrainedTokenizerFast(tokenizer_file=tokenizer_path)
    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({'pad_token': '</s>'})

    # --- 3. Initialize Model from Scratch ---
    print("Initializing model from scratch...")
    config = get_model_config(vocab_size=len(tokenizer), pad_token_id=tokenizer.pad_token_id)
    model = DeepseekV2ForCausalLM(config)
    print(f"Model created. Total parameters: {model.num_parameters() / 1_000_000:.2f}M")

    # --- 4. Setup On-the-Fly Datasets ---
    print("Setting up on-the-fly iterable datasets...")
    block_size = 2048
    
    train_files = {
        "dogri": "Datasets/dogri_corpus/dogri_train.txt",
        "english": "Datasets/english_corpus/english_train.txt",
        "hindi": "Datasets/hindi_corpus/hindi_train_cleaned.txt",
    }
    
    val_files = {
        "dogri": "Datasets/dogri_corpus/dogri_val.txt",
        "english": "Datasets/english_corpus/english_val.txt",
        "hindi": "Datasets/hindi_corpus/hindi_val_cleaned.txt",
    }
    
    train_dataset = MultilingualIterableDataset(
        tokenizer=tokenizer,
        file_paths=train_files,
        block_size=block_size,
        probabilities=[0.3, 0.35, 0.35],
        is_validation=False,
    )

    eval_dataset = MultilingualIterableDataset(
        tokenizer=tokenizer,
        file_paths=val_files,
        block_size=block_size,
        probabilities=[0.33, 0.34, 0.33],
        is_validation=True,
    )

    # --- 5. Define Training Arguments ---
    training_args = TrainingArguments(
        output_dir="./deepseek-v2-multilingual-116m",
        per_device_train_batch_size=4,
        gradient_accumulation_steps=16,
        max_steps=150000,
        learning_rate=3e-4,
        weight_decay=0.1,
        warmup_steps=2000,
        lr_scheduler_type="cosine",
        do_eval=True,
        eval_steps=1000,
        save_steps=1000,
        logging_strategy="steps",
        logging_steps=50,
        save_total_limit=3,
        bf16=True,
        dataloader_num_workers=16,
        report_to="wandb",
        run_name="deepseek-116m-rtx3000-stable",
    )

    # --- 6. Initialize Trainer ---
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
        # --- NEW: Pass the custom metrics function ---
        compute_metrics=compute_metrics,
    )

    # --- 7. Start Training ---
    print("Starting pre-training with on-the-fly tokenization...")
    trainer.train()
    
    # --- 8. Final Save ---
    print("Pre-training complete. Saving final model.")
    trainer.save_model("./deepseek-v2-multilingual-116m-final")

if __name__ == "__main__":
    run_pretraining()


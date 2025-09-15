<div align="center">
  
# 🌍 Trilingual Small Language Model (SLM)
### English • Hindi • Dogri
  
**A 116M parameter LLM built from scratch using the DeepSeek-V2 Lite architecture.** <br> 
Designed for resource-efficient pre-training, precise multilingual tokenization, and targeted parameter-efficient fine-tuning (PEFT) for cross-lingual reasoning. <br>
*Developed by Sushant Kumar (2024121004) @ IIIT Hyderabad*

[![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=for-the-badge&logo=PyTorch&logoColor=white)](https://pytorch.org/)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-F9AB00?style=for-the-badge&logo=huggingface&logoColor=white)](https://huggingface.co/)
[![Weights & Biases](https://img.shields.io/badge/Weights_&_Biases-FFBE00?style=for-the-badge&logo=WeightsAndBiases&logoColor=white)](https://wandb.ai/)
</div>

---

## 🚀 Overview

This repository represents an exhaustive, end-to-end pipeline for developing a **Trilingual Small Language Model (SLM)**. By prioritizing **Dogri** (a low-resource language) alongside English and Hindi, this project demonstrates how to effectively balance high-resource and low-resource languages during pre-training to prevent catastrophic forgetting and representation bias.

### ✨ Key Innovations & Findings
- **Architectural Backbone:** Leveraging the highly efficient [DeepSeek-V2](https://github.com/deepseek-ai/DeepSeek-V2) Lite Causal LM structure, scaled down to a nimble **116M parameters**.
- **Strategic Corpus Sampling:** The Dogri corpus (6.2M tokens) was meticulously aggregated from 7 sources (Bhashik, AI4Bharat BPCC, IndicCorpV2, etc.). To offset the massive English (~1.5B) and Hindi (~1.2B) datasets, the tokenizer training regimen uses **100% of the Dogri corpus** merged with a **5% sample** of the English and Hindi corpora.
- **Hardware-Conscious Training:** Pivoted from a disk-limited 4x NVIDIA 2080 Ti cluster to a powerful single NVIDIA RTX 5000 setup, utilizing a highly memory-efficient, on-the-fly streaming `MultilingualIterableDataset` to overcome strict SLURM scheduler RAM constraints.
- **Fine-Tuning Insights:** Uncovered a profound observation regarding under-trained models—while the model mastered next-token statistical patterns (low Perplexity of **5.67** at 46,000 steps), it struggled with generative global coherence. Consequently, LoRA fine-tuning successfully conquered the binary Classification Task (60% accuracy) but failed at the more complex Generative Word Order Task.

---

## 🏗️ Architecture & Pipeline

The project is structured sequentially across 5 distinct phases.

<div align="center">

**[ Phase 1: Data Prep ]** <br> 
⬇️ <br>
**[ Phase 2: Tokenizer Training ]** <br>
⬇️ <br>
**[ Phase 3: Pre-Training ]** <br>
⬇️ <br>
**[ Phase 4: SFT & LoRA ]** <br>
⬇️ <br>
**[ Phase 5: Inference & Eval ]**

</div>

### 📂 Phase 1: Data Preparation (`/Phase_1`)
The foundation of the model. 
- Aggregates high-quality monolingual data without relying on noisy Machine Translation (MT).
- Implements the 100/5/5 sampling rule via `prepare_tokenizer_data.py` to generate a statistically balanced `train.txt` representing all three languages equitably.

### 🔠 Phase 2: Tokenization (`/Phase_2`)
- `train_tokenizer.py`: Trains a Byte-Pair Encoding (BPE) model using SentencePiece parallelized across 40 CPU threads.
- Generates `multilingual_tokenizer.model` and `multilingual_tokenizer.vocab` with a fixed `VOCAB_SIZE = 64,000`. Achieved an exceptional unknown token rate of only **0.0015%**.

### 🧠 Phase 3: Base Pre-Training (`/Phase_3`)
- Initializes the `DeepseekV2ForCausalLM` from scratch.
- Streams large text chunks dynamically on-the-fly (Block Size: 2048) directly into a memory-efficient `dataloader` (tuned to 8 workers to avoid `SIGKILL` errors).
- Optimized for `bfloat16` precision. Ran successfully for **46,000 steps** (~0.33 epochs) over 70 hours before hitting compute node time limits, reaching an impressive validation perplexity of **5.67**.

### 🎯 Phase 4: Supervised Fine-Tuning (`/Phase_4`)
Transforming the base foundational model into a task-oriented reasoning engine using `SFTTrainer` and Parameter-Efficient Fine-Tuning (PEFT).
- **Task 1: Word Order:** Unscrambling randomized syntax. (Corpus mining approach, 20k samples).
- **Task 2: Semantic Search:** Binary evaluation of English-Hindi semantic equivalence (cfilt parallel corpus mining, 20k balanced pairs).
- **Stable LoRA Configuration:** Rank (r)=16, Alpha=32. After diagnosing catastrophic forgetting at higher learning rates, stability was achieved with a conservative learning rate of `2e-5`.

### 🔬 Phase 5: Inference & Analytics (`/Phase_5`)
- **Perplexity Scoring:** Rigorous block-wise sliding-window loss calculation over unseen validation sets.
- **Task Results:** 
  - Generative (Task 1): Model output remained character-level "babbling" due to the base model being under-trained for open-ended generation.
  - Classification (Task 2): Model successfully adapted its statistical representations, achieving **60% accuracy** on a rigorous evaluation test set.

---

## ⚙️ Quick Start Guide

### 1. Environment Setup
```bash
git clone https://github.com/your-username/Trilingual_SLM.git
cd Trilingual_SLM
pip install torch transformers sentencepiece peft trl datasets tqdm
```

### 2. Pre-Training from Scratch
```bash
cd Phase_3
python run_pretraining.py
```

### 3. LoRA Fine-Tuning
```bash
cd Phase_4
python ft_checkpoint.py --checkpoint_path "../Phase_3/deepseek-v2-multilingual-116m-final"
```

### 4. Running Inference
To run inference with the **base pre-trained model**:
```bash
cd Phase_5
python run_inference.py \
    --checkpoint_path "../Phase_3/deepseek-v2-multilingual-116m-final" \
    --prompt "Your Dogri, Hindi, or English text here"
```

To run targeted inference utilizing the **LoRA adapters**:
```bash
cd Phase_5
python run_inference_lora.py \
    --base_model_path "../Phase_3/deepseek-v2-multilingual-116m-final" \
    --lora_adapter_path "../Phase_4/finetuned-model-stable-checkpoint-46000" \
    --prompt "Does this sentence have the same meaning as..."
```

---

## 📈 Analysis & Documentation
Comprehensive evaluations, model architecture rationale, performance metrics, and strict error analyses are documented deeply in the provided analytical reports:
- 📄 **`FinalReport.pdf`**: Exhaustive summary of the architecture, training challenges, and downstream task accuracy.
- 📄 **`MidEvalReport.pdf`**: Mid-point architectural decisions, hardware limitations overcome, and tokenizer coverage statistics.
- 📄 **`Phase_5/ErrorAnalysis_Observation.pdf`**: Deep dive into edge-case syntax failures, perplexity visualizations (e.g., `Perplexity_32.png`, `Perplexity_44.png`), and model hallucination phenomena in cross-lingual latent space.

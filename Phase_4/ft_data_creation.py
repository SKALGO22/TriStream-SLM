import json
import random
from pathlib import Path
from tqdm.auto import tqdm
from datasets import load_dataset

def create_word_order_dataset(language_name: str, source_file: str, output_file: str, num_samples=20000, max_source_lines=1_000_000):
    """
    Creates a word order dataset using a fast sampling heuristic from the source file.
    It reads a large initial chunk of the file, then samples from that chunk.
    """
    print(f"\nCreating '{language_name}' word order dataset with {num_samples} samples...")
    
    source_path = Path(source_file)
    if not source_path.exists():
        print(f"ERROR: Source file not found at {source_file}.")
        return

    # --- Fast Sampling Strategy ---
    print(f"Reading up to {max_source_lines:,} lines from {source_file} for diverse sampling...")
    source_lines = []
    with open(source_path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= max_source_lines:
                break
            line = line.strip()
            if line:
                source_lines.append(line)
    
    if len(source_lines) < num_samples:
        print(f"Warning: Only {len(source_lines)} lines were read. Using all of them.")
        sentences_to_process = source_lines
    else:
        sentences_to_process = random.sample(source_lines, num_samples)

    # --- Generate all data in-memory for a smooth progress bar ---
    generated_samples = []
    for original_sentence in tqdm(sentences_to_process, desc=f"Generating '{language_name}' samples"):
        words = original_sentence.split()
        if len(words) < 4 or len(words) > 50: continue

        scrambled_words = words[:]
        while scrambled_words == words:
            random.shuffle(scrambled_words)
        
        scrambled_sentence = " ".join(scrambled_words)
        
        data = {
            "messages": [
                {"role": "system", "content": f"You are an expert in {language_name} grammar and syntax."},
                {"role": "user", "content": f"Unscramble this sentence: \"{scrambled_sentence}\""},
                {"role": "assistant", "content": original_sentence}
            ]
        }
        generated_samples.append(data)

    # --- Write all generated samples to file at once ---
    print(f"Writing {len(generated_samples)} samples to {output_file}...")
    with open(output_file, "w", encoding="utf-8") as f:
        for sample in generated_samples:
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")
            
    print(f"Successfully created {output_file} with {len(generated_samples)} samples.")

def create_semantic_search_dataset(filename="task2_semantic_search.jsonl", num_samples=20000):
    """
    Creates a large-scale, high-diversity dataset for cross-lingual semantic search
    by mining a parallel English-Hindi corpus.
    """
    print(f"\nCreating semantic search dataset with {num_samples} samples...")

    print("Loading the cfilt/iitb-english-hindi parallel corpus (this may download data)...")
    try:
        parallel_dataset = load_dataset("cfilt/iitb-english-hindi", split="train")
        translation_pairs = [t for t in parallel_dataset["translation"] if t.get('en') and t.get('hi')]
        print(f"Loaded {len(translation_pairs):,} parallel sentence pairs.")
    except Exception as e:
        print(f"ERROR: Could not load the parallel dataset. Error: {e}")
        return
        
    num_positive = num_samples // 2
    num_negative = num_samples - num_positive
    
    generated_samples = []

    # Generate Positive Samples in-memory
    print(f"Generating {num_positive:,} positive ('Yes') samples...")
    positive_samples = random.sample(translation_pairs, num_positive)
    for pair in tqdm(positive_samples, desc="Generating Positive Samples"):
        eng_query = pair['en']
        hin_doc = pair['hi']
        data = {
            "messages": [
                {"role": "system", "content": "You are a cross-lingual semantic search expert. Respond with only 'Yes' or 'No'."},
                {"role": "user", "content": f"If I search for \"{eng_query}\" in English, is this Hindi document relevant? Document: \"{hin_doc}\""},
                {"role": "assistant", "content": "Yes"}
            ]
        }
        generated_samples.append(data)
        
    # Generate Negative Samples in-memory
    print(f"Generating {num_negative:,} negative ('No') samples...")
    for _ in tqdm(range(num_negative), desc="Generating Negative Samples"):
        pair1, pair2 = random.sample(translation_pairs, 2)
        eng_query = pair1['en']
        hin_doc = pair2['hi']
        data = {
            "messages": [
                {"role": "system", "content": "You are a cross-lingual semantic search expert. Respond with only 'Yes' or 'No'."},
                {"role": "user", "content": f"If I search for \"{eng_query}\" in English, is this Hindi document relevant? Document: \"{hin_doc}\""},
                {"role": "assistant", "content": "No"}
            ]
        }
        generated_samples.append(data)

    # Shuffle and write all generated samples
    print("Shuffling samples...")
    random.shuffle(generated_samples)
    
    print(f"Writing {len(generated_samples)} samples to {filename}...")
    with open(filename, "w", encoding="utf-8") as f:
        for sample in generated_samples:
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")

    print(f"Successfully created {filename} with {len(generated_samples)} high-diversity samples.")


if __name__ == "__main__":
    output_dir = Path("finetune_data")
    output_dir.mkdir(exist_ok=True)
    
    english_source_file = "Datasets/english_corpus/english_train.txt"
    hindi_source_file = "Datasets/hindi_corpus/hindi_train_cleaned.txt"
    dogri_source_file = "Datasets/dogri_corpus/dogri_train.txt"
    
    create_word_order_dataset(
        language_name="English",
        source_file=english_source_file,
        output_file=(output_dir / "task1_word_order_english.jsonl"),
        num_samples=20000
    )
    
    create_word_order_dataset(
        language_name="Hindi",
        source_file=hindi_source_file,
        output_file=(output_dir / "task1_word_order_hindi.jsonl"),
        num_samples=20000
    )
    
    create_word_order_dataset(
        language_name="Dogri",
        source_file=dogri_source_file,
        output_file=(output_dir / "task1_word_order_dogri.jsonl"),
        num_samples=20000
    )
    
    create_semantic_search_dataset(
        filename=(output_dir / "task2_semantic_search_eng_hin.jsonl"),
        num_samples=20000
    )


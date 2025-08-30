#!/usr/bin/env python3
"""
Script to download and extract Dogri corpus from ltrciiith/bhashik-parallel-corpora-generic
Extracts all data where source_language or target_language is 'doi_Deva'
"""

import os
import argparse # <-- ADDED for command-line arguments
import pandas as pd
from datasets import load_dataset
from tqdm import tqdm
import logging
from pathlib import Path
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def create_output_directory():
    """Create the output directory if it doesn't exist"""
    output_dir = Path("dogri_additional")
    output_dir.mkdir(exist_ok=True)
    return output_dir

def extract_dogri_data(token=None): # <-- MODIFIED to accept token
    """
    Download and extract Dogri data from the Hugging Face dataset
    """
    output_dir = create_output_directory()
    
    # Output files
    dogri_source_file = output_dir / "dogri_source.txt"
    dogri_target_file = output_dir / "dogri_target.txt"
    dogri_pairs_file = output_dir / "dogri_parallel_pairs.txt"
    
    logger.info("Starting to load dataset from Hugging Face...")
    logger.info("This may take a while due to the large dataset size (19GB download)")
    
    try:
        # Load the dataset - explicitly specify train split only
        dataset = load_dataset("ltrciiith/bhashik-parallel-corpora-generic", 
                              split="train", 
                              verification_mode='no_checks',
                              token=token) # <-- MODIFIED to use token
        logger.info(f"Dataset loaded successfully. Total examples: {len(dataset)}")
        
        # ... (rest of the function is the same)
        dogri_source_count = 0
        dogri_target_count = 0
        dogri_pairs_count = 0
        
        with open(dogri_source_file, 'w', encoding='utf-8') as f_src, \
             open(dogri_target_file, 'w', encoding='utf-8') as f_tgt, \
             open(dogri_pairs_file, 'w', encoding='utf-8') as f_pairs:
            
            logger.info("Processing dataset to extract Dogri data...")
            
            batch_size = 10000
            for i in tqdm(range(0, len(dataset), batch_size), desc="Processing batches"):
                batch = dataset[i:i+batch_size]
                
                for j in range(len(batch['source_language'])):
                    source_lang = batch['source_language'][j]
                    target_lang = batch['target_language'][j]
                    source_text = batch['source_text'][j]
                    target_text = batch['target_text'][j]
                    domain = batch['domain'][j]
                    
                    if source_lang == 'doi_Deva':
                        f_src.write(f"{source_text}\n")
                        f_pairs.write(f"SRC_DOGRI\t{domain}\t{source_lang}\t{target_lang}\t{source_text}\t{target_text}\n")
                        dogri_source_count += 1
                    
                    if target_lang == 'doi_Deva':
                        f_tgt.write(f"{target_text}\n")
                        if source_lang != 'doi_Deva':
                            f_pairs.write(f"TGT_DOGRI\t{domain}\t{source_lang}\t{target_lang}\t{source_text}\t{target_text}\n")
                        dogri_target_count += 1
                    
                    if source_lang == 'doi_Deva' or target_lang == 'doi_Deva':
                        dogri_pairs_count += 1
        
        logger.info("Extraction completed!")
        logger.info(f"Dogri as source language: {dogri_source_count} sentences")
        logger.info(f"Dogri as target language: {dogri_target_count} sentences")
        logger.info(f"Total Dogri parallel pairs: {dogri_pairs_count}")
        
    except Exception as e:
        logger.error(f"Error occurred: {e}")
        raise

def extract_dogri_streaming(token=None): # <-- MODIFIED to accept token
    """
    Alternative method using streaming to handle large dataset more efficiently
    """
    output_dir = create_output_directory()
    
    # Output files
    dogri_source_file = output_dir / "dogri_source.txt"
    dogri_target_file = output_dir / "dogri_target.txt"
    dogri_pairs_file = output_dir / "dogri_parallel_pairs.txt"
    
    logger.info("Starting to stream dataset from Hugging Face...")
    
    try:
        # Load dataset in streaming mode
        dataset = load_dataset("ltrciiith/bhashik-parallel-corpora-generic", 
                             split="train", 
                             streaming=True,
                             verification_mode='no_checks',
                             token=token) # <-- MODIFIED to use token
        
        # ... (rest of the function is the same)
        dogri_source_count = 0
        dogri_target_count = 0
        processed_count = 0
        
        with open(dogri_source_file, 'w', encoding='utf-8') as f_src, \
             open(dogri_target_file, 'w', encoding='utf-8') as f_tgt, \
             open(dogri_pairs_file, 'w', encoding='utf-8') as f_pairs:
            
            logger.info("Processing dataset stream to extract Dogri data...")
            
            for example in tqdm(dataset, desc="Processing examples"):
                source_lang = example['source_language']
                target_lang = example['target_language']
                source_text = example['source_text']
                target_text = example['target_text']
                domain = example['domain']
                
                processed_count += 1
                
                if source_lang == 'doi_Deva':
                    f_src.write(f"{source_text}\n")
                    f_pairs.write(f"SRC_DOGRI\t{domain}\t{source_lang}\t{target_lang}\t{source_text}\t{target_text}\n")
                    dogri_source_count += 1
                
                if target_lang == 'doi_Deva':
                    f_tgt.write(f"{target_text}\n")
                    if source_lang != 'doi_Deva':
                        f_pairs.write(f"TGT_DOGRI\t{domain}\t{source_lang}\t{target_lang}\t{source_text}\t{target_text}\n")
                    dogri_target_count += 1
                
                if processed_count % 100000 == 0:
                    logger.info(f"Processed {processed_count} examples. "
                              f"Found {dogri_source_count} Dogri source, "
                              f"{dogri_target_count} Dogri target")
        
        logger.info("Extraction completed!")
        logger.info(f"Total examples processed: {processed_count}")
        logger.info(f"Dogri as source language: {dogri_source_count} sentences")
        logger.info(f"Dogri as target language: {dogri_target_count} sentences")
        
    except Exception as e:
        logger.error(f"Error occurred: {e}")
        raise

# Replace the old version of this function with this one

def extract_dogri_direct_parquet(token=None, start_file=0): # <-- MODIFIED to accept start_file
    """
    Alternative method using direct parquet file loading to bypass dataset loading issues
    """
    output_dir = create_output_directory()
    
    # Output files
    dogri_source_file = output_dir / "dogri_source.txt"
    dogri_target_file = output_dir / "dogri_target.txt"
    dogri_pairs_file = output_dir / "dogri_parallel_pairs.txt"
    
    logger.info("Starting to load dataset using direct parquet file approach...")
    
    try:
        api = HfApi(token=token)
        
        logger.info("Listing repository files...")
        files = api.list_repo_files(
            "ltrciiith/bhashik-parallel-corpora-generic", 
            repo_type="dataset"
        )
        # The list of files is naturally sorted, e.g., train-00000, train-00001, ...
        train_files = [f for f in files if f.startswith('data/train-') and f.endswith('.parquet')]
        
        if not train_files:
            logger.error("No training parquet files found. Check repository structure or authentication.")
            return

        logger.info(f"Found a total of {len(train_files)} training parquet files.")

        # --- START OF NEW LOGIC ---
        if start_file > 0 and start_file < len(train_files):
            logger.info(f"Skipping the first {start_file} files as requested.")
            files_to_process = train_files[start_file:]
        else:
            files_to_process = train_files
        
        logger.info(f"Starting processing from file: {files_to_process[0]}")
        logger.info(f"Number of files to process: {len(files_to_process)}")
        # --- END OF NEW LOGIC ---
        
        # ... (rest of the function is the same, just iterates over the new list)
        dogri_source_count = 0
        dogri_target_count = 0
        processed_count = 0
        
        with open(dogri_source_file, 'w', encoding='utf-8') as f_src, \
             open(dogri_target_file, 'w', encoding='utf-8') as f_tgt, \
             open(dogri_pairs_file, 'w', encoding='utf-8') as f_pairs:
            
            # <-- MODIFIED to iterate over the sliced list
            for i, file_path in enumerate(tqdm(files_to_process, desc="Processing parquet files")):
                # The rest of the loop remains exactly the same...
                logger.info(f"Processing file {start_file + i + 1}/{len(train_files)}: {file_path}")
                
                try:
                    local_file = hf_hub_download(
                        repo_id="ltrciiith/bhashik-parallel-corpora-generic",
                        filename=file_path,
                        repo_type="dataset",
                        token=token
                    )
                    
                    table = pq.read_table(local_file)
                    df = table.to_pandas()
                    
                    for _, row in df.iterrows():
                        source_lang = row['source_language']
                        target_lang = row['target_language']
                        source_text = str(row['source_text'])
                        target_text = str(row['target_text'])
                        domain = row['domain']
                        
                        processed_count += 1
                        
                        if source_lang == 'doi_Deva':
                            f_src.write(f"{source_text}\n")
                            f_pairs.write(f"SRC_DOGRI\t{domain}\t{source_lang}\t{target_lang}\t{source_text}\t{target_text}\n")
                            dogri_source_count += 1
                        
                        if target_lang == 'doi_Deva':
                            f_tgt.write(f"{target_text}\n")
                            if source_lang != 'doi_Deva':
                                f_pairs.write(f"TGT_DOGRI\t{domain}\t{source_lang}\t{target_lang}\t{source_text}\t{target_text}\n")
                            dogri_target_count += 1
                    
                    os.remove(local_file)
                    
                except Exception as file_error:
                    logger.warning(f"Error processing file {file_path}: {file_error}")
                    continue
        
        logger.info("Extraction completed!")
        logger.info(f"Total examples processed: {processed_count}")
        logger.info(f"Dogri as source language: {dogri_source_count} sentences")
        logger.info(f"Dogri as target language: {dogri_target_count} sentences")
        
    except Exception as e:
        logger.error(f"Error occurred: {e}. Make sure you have accepted the terms on the dataset page and provided a valid token.")
        raise

# Replace the old main function with this one
def main():
    """Main function to run the extraction"""
    parser = argparse.ArgumentParser(description="Download and extract Dogri corpus from the Bhashik dataset.")
    parser.add_argument("choice", choices=['1', '2', '3'], help="Extraction method: 1=Standard, 2=Streaming, 3=Direct Parquet")
    parser.add_argument("--token", type=str, default=None, help="Your Hugging Face Hub access token.")
    # --- NEW ARGUMENT ---
    parser.add_argument("--start-file", type=int, default=0, help="For Method 3 only. The file number to start processing from (e.g., 150 to skip the first 150 files).")
    args = parser.parse_args()

    logger.info("Dogri Corpus Extractor")
    # ... (rest of the function is the same until the logic block)

    # Check if output directory already has files
    output_dir = Path("dogri_additional")
    if output_dir.exists() and any(output_dir.iterdir()):
        response = input(f"Output directory '{output_dir}' already exists and contains files. Continue? (y/n): ")
        if response.lower() != 'y':
            logger.info("Extraction cancelled by user.")
            return
    
    # Use the choice from the command-line argument
    if args.choice == "1":
        logger.info("Using standard extraction method...")
        extract_dogri_data(token=args.token)
    elif args.choice == "2":
        logger.info("Using streaming extraction method...")
        extract_dogri_streaming(token=args.token)
    elif args.choice == "3":
        logger.info("Using direct parquet extraction method...")
        # --- PASS THE NEW ARGUMENT ---
        extract_dogri_direct_parquet(token=args.token, start_file=args.start_file)

if __name__ == "__main__":
    main()
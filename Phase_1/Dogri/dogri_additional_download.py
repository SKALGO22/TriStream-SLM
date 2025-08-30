#!/usr/bin/env python3
"""
download_dogri_additional_sources.py

Download additional Dogri sources and save as raw text files:
 - IndicCorpV2 (ai4bharat/IndicCorpV2) -> dogri_indiccorpv2_raw.txt
 - Rasa (ai4bharat/Rasa) -> dogri_rasa_raw.txt
 - IndicVoices (ai4bharat/IndicVoices) -> dogri_indicvoices_raw.txt
 - IN22-Conv (ai4bharat/IN22-Conv) -> dogri_in22conv_raw.txt
 - IN22-Gen (ai4bharat/IN22-Gen) -> dogri_in22gen_raw.txt
 - Bhashik Parallel Corpora (ltrciiith/bhashik-parallel-corpora-generic) -> dogri_bhashik_raw.txt & eng_bhashik_raw.txt

Features:
 - Robust error handling and fallbacks for different dataset structures
 - Smart column detection for text extraction
 - Deduplication using SHA-1 hashing
 - Progress tracking and detailed logging
 - Parallel corpus handling for translation pairs
 - Streaming support for large datasets

Requirements:
 pip install datasets huggingface-hub pyarrow pandas tqdm
"""

import os
import argparse
import hashlib
import json
import re
from html import unescape
from tqdm.auto import tqdm
from typing import Optional, Tuple, List, Dict, Any

# HF libs
from datasets import load_dataset
from datasets import features as ds_features
from huggingface_hub import HfApi

# Optional heavy readers
try:
    import pyarrow.parquet as pq
    import pandas as pd
except Exception:
    pq = None
    pd = None

# ---------------------------
# Helper functions
# ---------------------------
def _clean_line_light(s: str) -> str:
    """Light cleaning of text lines"""
    if s is None:
        return ""
    s = unescape(str(s))
    # Remove HTML tags and URLs, normalize whitespace
    s = re.sub(r'<[^>]+>', ' ', s)
    s = re.sub(r'https?://\S+', ' ', s)
    s = re.sub(r'\s+', ' ', s)
    return s.strip()

def _sha1(s: str) -> str:
    """Generate SHA-1 hash for deduplication"""
    return hashlib.sha1(s.encode('utf-8')).hexdigest()

def _get_text_columns(features: Dict[str, Any]) -> List[str]:
    """Detect text-like columns in dataset features"""
    text_cols = []
    for name, feat in features.items():
        try:
            if isinstance(feat, ds_features.Value) and getattr(feat, "dtype", None) == "string":
                text_cols.append(name)
        except Exception:
            if "string" in str(feat).lower() or "utf8" in str(feat).lower():
                text_cols.append(name)
    return text_cols

def _choose_best_text_column(text_cols: List[str], preferred_names: List[str]) -> Optional[str]:
    """Choose the best text column based on preferences"""
    for p in preferred_names:
        for c in text_cols:
            if p in c.lower():
                return c
    return text_cols[0] if text_cols else None

def _write_unique_lines(lines: List[str], out_path: str, seen: set) -> int:
    """Write unique lines to file, tracking duplicates"""
    written = 0
    with open(out_path + ".tmp", "a", encoding="utf-8") as fout:
        for line in lines:
            if not line:
                continue
            h = _sha1(line)
            if h in seen:
                continue
            seen.add(h)
            fout.write(line + "\n")
            written += 1
    return written

# ---------------------------
# Dataset extractors
# ---------------------------

def extract_indiccorpv2(out_path: str, hf_token: str = None, max_examples: int = None) -> Tuple[str, int]:
    """
    Extract from ai4bharat/IndicCorpV2 with split doi_Deva
    This dataset has verbatim and normalized columns
    """
    print("[IndicCorpV2] Loading ai4bharat/IndicCorpV2 split=doi_Deva")
    
    try:
        ds = load_dataset("ai4bharat/IndicCorpV2", split="doi_Deva", streaming=True, token=hf_token)
    except Exception as e:
        print(f"[IndicCorpV2] Failed to load: {e}")
        return out_path, 0
    
    # Look for text columns - IndicCorpV2 often has 'verbatim' and 'normalized' columns
    preferred_columns = ["normalized", "verbatim", "text", "sentence", "content"]
    
    written = 0
    seen = set()
    
    with open(out_path + ".tmp", "w", encoding="utf-8") as fout:
        for i, rec in enumerate(ds):
            if max_examples and written >= max_examples:
                break
                
            # Try to extract text from preferred columns
            text_found = False
            for col_name in preferred_columns:
                if col_name in rec and rec[col_name]:
                    val = str(rec[col_name]).strip()
                    if val:
                        cleaned = _clean_line_light(val)
                        if cleaned:
                            h = _sha1(cleaned)
                            if h not in seen:
                                seen.add(h)
                                fout.write(cleaned + "\n")
                                written += 1
                                text_found = True
                                break
            
            # Fallback: try all string fields
            if not text_found:
                for key, value in rec.items():
                    if isinstance(value, str) and len(value.strip()) > 5:
                        cleaned = _clean_line_light(value)
                        if cleaned:
                            h = _sha1(cleaned)
                            if h not in seen:
                                seen.add(h)
                                fout.write(cleaned + "\n")
                                written += 1
                                break
            
            if written % 5000 == 0 and written > 0:
                print(f"[IndicCorpV2] Written {written} lines (processed {i+1} examples)")
    
    os.replace(out_path + ".tmp", out_path)
    print(f"[IndicCorpV2] Done. Wrote {written} unique lines to {out_path}")
    return out_path, written

def extract_rasa(out_path: str, hf_token: str = None, max_examples: int = None) -> Tuple[str, int]:
    """
    Extract from ai4bharat/Rasa subset doi_Deva (train and val splits)
    Removes audio columns to avoid torchcodec errors
    """
    print("[Rasa] Loading ai4bharat/Rasa subset=doi_Deva")
    
    written = 0
    seen = set()
    
    with open(out_path + ".tmp", "w", encoding="utf-8") as fout:
        for split in ["train", "validation"]:
            try:
                # Load dataset first to inspect and remove audio columns
                ds = load_dataset("ai4bharat/Rasa", "Dogri", split=split, token=hf_token)
                print(f"[Rasa] Processing split: {split}")
                
                # Detect and remove audio columns (like in Shrutilipi extractor)
                audio_cols = [name for name, feat in ds.features.items() if isinstance(feat, ds_features.Audio)]
                if not audio_cols:
                    audio_cols = [name for name, feat in ds.features.items() 
                                 if "audio" in str(feat).lower() or "audio" in name.lower()]
                if audio_cols:
                    print(f"[Rasa] Found audio columns; removing to avoid audio decoding: {audio_cols}")
                    try:
                        ds = ds.remove_columns(audio_cols)
                    except Exception as e:
                        print(f"[Rasa] Warning: remove_columns failed: {e}")
                
                for i, rec in enumerate(ds):
                    if max_examples and written >= max_examples:
                        break
                    
                    # Rasa datasets often have 'text', 'sentence', or 'utterance' columns
                    preferred_cols = ["text", "sentence", "utterance", "input", "query", "content"]
                    text_found = False
                    
                    for col in preferred_cols:
                        if col in rec and rec[col]:
                            val = str(rec[col]).strip()
                            if val:
                                cleaned = _clean_line_light(val)
                                if cleaned:
                                    h = _sha1(cleaned)
                                    if h not in seen:
                                        seen.add(h)
                                        fout.write(cleaned + "\n")
                                        written += 1
                                        text_found = True
                                        break
                    
                    # Fallback to any string field (excluding audio-related fields)
                    if not text_found:
                        for key, value in rec.items():
                            if (isinstance(value, str) and len(value.strip()) > 3 and 
                                "audio" not in key.lower() and "file" not in key.lower()):
                                cleaned = _clean_line_light(value)
                                if cleaned:
                                    h = _sha1(cleaned)
                                    if h not in seen:
                                        seen.add(h)
                                        fout.write(cleaned + "\n")
                                        written += 1
                                        break
                    
                    if written % 2000 == 0 and written > 0:
                        print(f"[Rasa] Written {written} lines (split: {split}, processed {i+1})")
                        
            except Exception as e:
                print(f"[Rasa] Failed to load split {split}: {e}")
                continue
    
    os.replace(out_path + ".tmp", out_path)
    print(f"[Rasa] Done. Wrote {written} unique lines to {out_path}")
    return out_path, written

def extract_indicvoices(out_path: str, hf_token: str = None, max_examples: int = None) -> Tuple[str, int]:
    """
    Extract from ai4bharat/IndicVoices subset doi_Deva (train and valid splits)
    This is a speech dataset, so we want transcript/text columns
    Removes audio columns to avoid torchcodec errors
    """
    print("[IndicVoices] Loading ai4bharat/IndicVoices subset=doi_Deva")
    
    written = 0
    seen = set()
    
    with open(out_path + ".tmp", "w", encoding="utf-8") as fout:
        for split in ["train", "validation"]:
            try:
                # Load dataset first to inspect and remove audio columns
                ds = load_dataset("ai4bharat/IndicVoices", "dogri", split=split, token=hf_token)
                print(f"[IndicVoices] Processing split: {split}")
                
                # Detect and remove audio columns (like in Shrutilipi extractor)
                audio_cols = [name for name, feat in ds.features.items() if isinstance(feat, ds_features.Audio)]
                if not audio_cols:
                    audio_cols = [name for name, feat in ds.features.items() 
                                 if "audio" in str(feat).lower() or "audio" in name.lower()]
                if audio_cols:
                    print(f"[IndicVoices] Found audio columns; removing to avoid audio decoding: {audio_cols}")
                    try:
                        ds = ds.remove_columns(audio_cols)
                    except Exception as e:
                        print(f"[IndicVoices] Warning: remove_columns failed: {e}")
                
                for i, rec in enumerate(ds):
                    if max_examples and written >= max_examples:
                        break
                    
                    # IndicVoices likely has transcript/text columns (it's a speech dataset)
                    preferred_cols = ["transcript", "text", "sentence", "utterance", "transcription", "content"]
                    text_found = False
                    
                    for col in preferred_cols:
                        if col in rec and rec[col]:
                            val = str(rec[col]).strip()
                            if val:
                                cleaned = _clean_line_light(val)
                                if cleaned:
                                    h = _sha1(cleaned)
                                    if h not in seen:
                                        seen.add(h)
                                        fout.write(cleaned + "\n")
                                        written += 1
                                        text_found = True
                                        break
                    
                    # Fallback to any substantial string field (excluding audio/file-related fields)
                    if not text_found:
                        for key, value in rec.items():
                            if (isinstance(value, str) and len(value.strip()) > 5 and
                                key.lower() not in ["id", "file", "path", "speaker", "gender", "age"] and
                                "audio" not in key.lower() and "filepath" not in key.lower()):
                                cleaned = _clean_line_light(value)
                                if cleaned:
                                    h = _sha1(cleaned)
                                    if h not in seen:
                                        seen.add(h)
                                        fout.write(cleaned + "\n")
                                        written += 1
                                        break
                    
                    if written % 5000 == 0 and written > 0:
                        print(f"[IndicVoices] Written {written} lines (split: {split}, processed {i+1})")
                        
            except Exception as e:
                print(f"[IndicVoices] Failed to load split {split}: {e}")
                continue
    
    os.replace(out_path + ".tmp", out_path)
    print(f"[IndicVoices] Done. Wrote {written} unique lines to {out_path}")
    return out_path, written

def extract_in22_dataset(dataset_name: str, out_path: str, hf_token: str = None, max_examples: int = None) -> Tuple[str, int]:
    """
    Extract from ai4bharat/IN22-Conv or ai4bharat/IN22-Gen
    These have test split with doi_Deva column
    """
    print(f"[{dataset_name}] Loading ai4bharat/{dataset_name} split=test")
    
    try:
        ds = load_dataset(f"ai4bharat/{dataset_name}", split="test", streaming=True, token=hf_token)
    except Exception as e:
        print(f"[{dataset_name}] Failed to load: {e}")
        return out_path, 0
    
    written = 0
    seen = set()
    
    with open(out_path + ".tmp", "w", encoding="utf-8") as fout:
        for i, rec in enumerate(ds):
            if max_examples and written >= max_examples:
                break
            
            # Look for doi_Deva column specifically
            if "doi_Deva" in rec and rec["doi_Deva"]:
                val = str(rec["doi_Deva"]).strip()
                if val:
                    cleaned = _clean_line_light(val)
                    if cleaned:
                        h = _sha1(cleaned)
                        if h not in seen:
                            seen.add(h)
                            fout.write(cleaned + "\n")
                            written += 1
            else:
                # Fallback: look for other Dogri-related columns
                for key, value in rec.items():
                    if ("doi" in key.lower() or "dogri" in key.lower()) and isinstance(value, str):
                        val = str(value).strip()
                        if val:
                            cleaned = _clean_line_light(val)
                            if cleaned:
                                h = _sha1(cleaned)
                                if h not in seen:
                                    seen.add(h)
                                    fout.write(cleaned + "\n")
                                    written += 1
                                    break
            
            if written % 1000 == 0 and written > 0:
                print(f"[{dataset_name}] Written {written} lines (processed {i+1} examples)")
    
    os.replace(out_path + ".tmp", out_path)
    print(f"[{dataset_name}] Done. Wrote {written} unique lines to {out_path}")
    return out_path, written

def extract_bhashik_parallel(out_dogri: str, out_eng: str, hf_token: str = None, max_pairs: int = None) -> Tuple[str, str, int]:
    """
    Extract from ltrciiith/bhashik-parallel-corpora-generic
    This is a parallel corpus with source/target language pairs
    """
    print("[BhashikParallel] Loading ltrciiith/bhashik-parallel-corpora-generic")
    
    written = 0
    seen = set()
    
    with open(out_dogri + ".tmp", "w", encoding="utf-8") as fout_d, \
         open(out_eng + ".tmp", "w", encoding="utf-8") as fout_e:
        
        for split in ["train", "test"]:
            try:
                ds = load_dataset("ltrciiith/bhashik-parallel-corpora-generic", split=split, streaming=True, token=hf_token)
                print(f"[BhashikParallel] Processing split: {split}")
                
                for i, rec in enumerate(ds):
                    if max_pairs and written >= max_pairs:
                        break
                    
                    # Look for Dogri (doi) language pairs
                    src_lang = rec.get("source_language", "").strip().lower()
                    tgt_lang = rec.get("target_language", "").strip().lower()
                    src_text = rec.get("source_text", "").strip()
                    tgt_text = rec.get("target_text", "").strip()
                    
                    dogri_text = None
                    english_text = None
                    
                    # Check for Dogri-English pairs (either direction)
                    if src_lang == "doi" and tgt_lang in ["eng", "en", "english"]:
                        dogri_text = src_text
                        english_text = tgt_text
                    elif tgt_lang == "doi" and src_lang in ["eng", "en", "english"]:
                        dogri_text = tgt_text
                        english_text = src_text
                    elif "doi" in src_lang and ("eng" in tgt_lang or "en" in tgt_lang):
                        dogri_text = src_text
                        english_text = tgt_text
                    elif "doi" in tgt_lang and ("eng" in src_lang or "en" in src_lang):
                        dogri_text = tgt_text
                        english_text = src_text
                    
                    if dogri_text and english_text:
                        # Clean both texts
                        dogri_clean = _clean_line_light(dogri_text)
                        english_clean = _clean_line_light(english_text)
                        
                        if dogri_clean and english_clean:
                            # Use Dogri text for deduplication key
                            h = _sha1(dogri_clean)
                            if h not in seen:
                                seen.add(h)
                                fout_d.write(dogri_clean + "\n")
                                fout_e.write(english_clean + "\n")
                                written += 1
                    
                    if written % 5000 == 0 and written > 0:
                        print(f"[BhashikParallel] Written {written} pairs (split: {split}, processed {i+1})")
                        
            except Exception as e:
                print(f"[BhashikParallel] Failed to load split {split}: {e}")
                continue
    
    # Replace temp files
    os.replace(out_dogri + ".tmp", out_dogri)
    os.replace(out_eng + ".tmp", out_eng)
    
    print(f"[BhashikParallel] Done. Wrote {written} pairs -> {out_dogri}, {out_eng}")
    return out_dogri, out_eng, written

# ---------------------------
# Main CLI flow
# ---------------------------
def main():
    parser = argparse.ArgumentParser(description="Download additional Dogri language sources")
    parser.add_argument("--outdir", default="dogri_additional", help="Output directory for raw files")
    parser.add_argument("--hf_token", default=None, help="Hugging Face token (or set HUGGINGFACE_HUB_TOKEN env)")
    parser.add_argument("--max_indiccorpv2", type=int, default=None, help="Max examples from IndicCorpV2")
    parser.add_argument("--max_rasa", type=int, default=None, help="Max examples from Rasa")
    parser.add_argument("--max_indicvoices", type=int, default=None, help="Max examples from IndicVoices")
    parser.add_argument("--max_in22conv", type=int, default=None, help="Max examples from IN22-Conv")
    parser.add_argument("--max_in22gen", type=int, default=None, help="Max examples from IN22-Gen")
    parser.add_argument("--max_bhashik_pairs", type=int, default=None, help="Max pairs from Bhashik corpus")
    
    args = parser.parse_args()
    
    # Get HF token from args or environment
    hf_token = args.hf_token or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    
    # Create output directory
    os.makedirs(args.outdir, exist_ok=True)
    
    # Define output file paths
    indiccorpv2_out = os.path.join(args.outdir, "dogri_indiccorpv2_raw.txt")
    rasa_out = os.path.join(args.outdir, "dogri_rasa_raw.txt")
    indicvoices_out = os.path.join(args.outdir, "dogri_indicvoices_raw.txt")
    in22conv_out = os.path.join(args.outdir, "dogri_in22conv_raw.txt")
    in22gen_out = os.path.join(args.outdir, "dogri_in22gen_raw.txt")
    bhashik_dogri_out = os.path.join(args.outdir, "dogri_bhashik_raw.txt")
    bhashik_eng_out = os.path.join(args.outdir, "eng_bhashik_raw.txt")
    
    summary = {}
    
    # Extract from each source
    print("=== Starting extraction from additional Dogri sources ===\n")
    
    # 1. IndicCorpV2
    try:
        path, count = extract_indiccorpv2(indiccorpv2_out, hf_token, args.max_indiccorpv2)
        summary["indiccorpv2_lines"] = count
        summary["indiccorpv2_path"] = path
    except Exception as e:
        print(f"IndicCorpV2 extraction failed: {e}")
        summary["indiccorpv2_lines"] = 0
        summary["indiccorpv2_path"] = None
    
    # 2. Rasa
    try:
        path, count = extract_rasa(rasa_out, hf_token, args.max_rasa)
        summary["rasa_lines"] = count
        summary["rasa_path"] = path
    except Exception as e:
        print(f"Rasa extraction failed: {e}")
        summary["rasa_lines"] = 0
        summary["rasa_path"] = None
    
    # 3. IndicVoices
    try:
        path, count = extract_indicvoices(indicvoices_out, hf_token, args.max_indicvoices)
        summary["indicvoices_lines"] = count
        summary["indicvoices_path"] = path
    except Exception as e:
        print(f"IndicVoices extraction failed: {e}")
        summary["indicvoices_lines"] = 0
        summary["indicvoices_path"] = None
    
    # 4. IN22-Conv
    try:
        path, count = extract_in22_dataset("IN22-Conv", in22conv_out, hf_token, args.max_in22conv)
        summary["in22conv_lines"] = count
        summary["in22conv_path"] = path
    except Exception as e:
        print(f"IN22-Conv extraction failed: {e}")
        summary["in22conv_lines"] = 0
        summary["in22conv_path"] = None
    
    # 5. IN22-Gen
    try:
        path, count = extract_in22_dataset("IN22-Gen", in22gen_out, hf_token, args.max_in22gen)
        summary["in22gen_lines"] = count
        summary["in22gen_path"] = path
    except Exception as e:
        print(f"IN22-Gen extraction failed: {e}")
        summary["in22gen_lines"] = 0
        summary["in22gen_path"] = None
    
    # 6. Bhashik Parallel Corpora
    '''try:
        d_path, e_path, count = extract_bhashik_parallel(bhashik_dogri_out, bhashik_eng_out, hf_token, args.max_bhashik_pairs)
        summary["bhashik_pairs"] = count
        summary["bhashik_dogri_path"] = d_path
        summary["bhashik_eng_path"] = e_path
    except Exception as e:
        print(f"Bhashik Parallel extraction failed: {e}")
        summary["bhashik_pairs"] = 0
        summary["bhashik_dogri_path"] = None
        summary["bhashik_eng_path"] = None'''
    
    # Write summary
    summary_path = os.path.join(args.outdir, "additional_download_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    
    # Calculate total lines extracted
    total_lines = sum([
        summary.get("indiccorpv2_lines", 0),
        summary.get("rasa_lines", 0),
        summary.get("indicvoices_lines", 0),
        summary.get("in22conv_lines", 0),
        summary.get("in22gen_lines", 0),
        summary.get("bhashik_pairs", 0)
    ])
    
    print("\n=== Extraction Complete ===")
    print(f"Total lines extracted: {total_lines:,}")
    print(f"Summary written to: {summary_path}")
    print("\nDetailed summary:")
    print(json.dumps(summary, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
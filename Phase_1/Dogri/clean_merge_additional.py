#!/usr/bin/env python3
"""
clean_merge_dogri_additional.py

Comprehensive cleaning, segmentation, deduplication, and merging for Dogri corpus from dogri_additional folder.

Inputs (expected in dogri_additional):
 - dogri_in22conv_raw.txt
 - dogri_in22gen_raw.txt
 - dogri_indiccorpv2_raw.txt
 - dogri_indicvoices_raw.txt
 - dogri_rasa_raw.txt
 - dogri_source.txt
 - dogri_target.txt

Outputs (in outdir):
 - dogri_in22conv_clean.txt
 - dogri_in22gen_clean.txt
 - dogri_indiccorpv2_clean.txt
 - dogri_indicvoices_clean.txt
 - dogri_rasa_clean.txt
 - dogri_source_clean.txt
 - dogri_target_clean.txt
 - dogri_all_additional_clean.txt
 - dogri_additional_train.txt / dogri_additional_val.txt / dogri_additional_test.txt
 - clean_summary_additional.json
"""

import os, re, argparse, unicodedata, hashlib, json, random
from html import unescape
from typing import Tuple

# Regexes
DEVANAGARI_RE = re.compile(r'[\u0900-\u097F]')
LATIN_RE = re.compile(r'[A-Za-z]')
URL_RE = re.compile(r'https?://\S+')
HTML_TAG_RE = re.compile(r'<[^>]+>')
MULTI_WS_RE = re.compile(r'\s+')
SENT_SPLIT_RE = re.compile(r'[।\.\?!]+')

# Allowed punctuation we keep (you can extend)
ALLOWED_PUNCT = set(list("।.?!,:;'\"()[]{}-—–/\\·•—"))

def normalize_text(s: str) -> str:
    if s is None:
        return ""
    s = unescape(str(s))
    s = unicodedata.normalize("NFC", s)
    s = HTML_TAG_RE.sub(" ", s)
    s = URL_RE.sub(" ", s)
    s = s.replace("\r", " ").replace("\n", " ")
    s = MULTI_WS_RE.sub(" ", s)
    s = s.strip()
    # Normalize dashes
    s = s.replace("—", "-").replace("–", "-")
    return s

def remove_unwanted_chars_keep_digits_and_deva(s: str, allow_code_mixed: bool = False) -> str:
    out = []
    for ch in s:
        # keep Devanagari block
        if '\u0900' <= ch <= '\u097F':
            out.append(ch); continue
        # keep ascii digits 0-9 and Devanagari digits
        if '0' <= ch <= '9' or '\u0966' <= ch <= '\u096F':
            out.append(ch); continue
        # keep allowed punctuation and whitespace
        if ch in ALLOWED_PUNCT or ch.isspace():
            out.append(ch); continue
        # For code-mixed mode, also keep Latin letters
        if allow_code_mixed and ('A' <= ch <= 'Z' or 'a' <= ch <= 'z'):
            out.append(ch); continue
        # drop everything else
    return ''.join(out).strip()

def segment_sentences(line: str):
    parts = SENT_SPLIT_RE.split(line)
    out = []
    for p in parts:
        p = p.strip()
        if p:
            out.append(p)
    return out

def sha1(s: str) -> str:
    return hashlib.sha1(s.encode('utf-8')).hexdigest()

def clean_and_segment_file(in_path: str, out_path: str, dedupe_set: set, min_tokens:int, max_tokens:int, deva_threshold:float, allow_code_mixed:bool = False) -> dict:
    """Clean a monolingual file: normalize, optionally drop Latin, remove unwanted chars, segment, filter, dedupe."""
    kept = dropped = 0
    chars = 0; ws_tokens = 0
    
    if not os.path.exists(in_path):
        print(f"Warning: Input file {in_path} does not exist, skipping.")
        return {"kept": 0, "dropped": 0, "chars": 0, "ws_tokens": 0}
    
    with open(out_path + ".tmp", "w", encoding="utf-8") as fout:
        with open(in_path, encoding="utf-8") as fin:
            for raw in fin:
                s = normalize_text(raw)
                if not s:
                    dropped += 1; continue
                
                # For code-mixed version, we're more permissive with Latin
                if not allow_code_mixed:
                    # drop if Latin letters present (strict mode)
                    if LATIN_RE.search(s):
                        dropped += 1; continue
                else:
                    # For code-mixed: only drop if Latin dominates over Devanagari
                    latin_count = len(LATIN_RE.findall(s))
                    deva_count = len(DEVANAGARI_RE.findall(s))
                    if latin_count > 0 and deva_count == 0:
                        # Pure English/Latin text - drop it
                        dropped += 1; continue
                    if latin_count > deva_count * 2:
                        # Too much Latin compared to Devanagari - likely poor quality
                        dropped += 1; continue
                
                s2 = remove_unwanted_chars_keep_digits_and_deva(s, allow_code_mixed)
                if not s2:
                    dropped += 1; continue
                # segment into sentences
                sents = segment_sentences(s2)
                for sent in sents:
                    toks = sent.split()
                    if len(toks) < min_tokens or len(toks) > max_tokens:
                        dropped += 1; continue
                    dev_count = len(DEVANAGARI_RE.findall(sent))
                    if dev_count / max(1, len(sent)) < deva_threshold:
                        dropped += 1; continue
                    key = sha1(sent)
                    if key in dedupe_set:
                        # do not count again, but not considered dropped here
                        continue
                    dedupe_set.add(key)
                    fout.write(sent + "\n")
                    kept += 1
                    chars += len(sent); ws_tokens += len(toks)
    # replace file atomically
    os.replace(out_path + ".tmp", out_path)
    return {"kept": kept, "dropped": dropped, "chars": chars, "ws_tokens": ws_tokens}

def merge_cleaned(inputs: list, out_all: str, dedupe_set: set) -> int:
    written = 0
    with open(out_all, "w", encoding="utf-8") as fout:
        for p in inputs:
            if not os.path.exists(p):
                continue
            with open(p, encoding="utf-8") as fin:
                for l in fin:
                    s = l.strip()
                    if not s: continue
                    k = sha1(s)
                    if k in dedupe_set: continue
                    dedupe_set.add(k)
                    fout.write(s + "\n")
                    written += 1
    return written

def compute_basic_stats(fp: str):
    lines = chars = ws = 0
    if not os.path.exists(fp):
        return {"lines": 0, "chars": 0, "ws_tokens": 0, "char_token_est": 0}
    
    with open(fp, encoding="utf-8") as f:
        for l in f:
            s = l.strip()
            if not s: continue
            lines += 1; chars += len(s); ws += len(s.split())
    return {"lines": lines, "chars": chars, "ws_tokens": ws, "char_token_est": chars // 4 if chars > 0 else 0}

def write_splits(in_fp: str, outdir: str, train_ratio=0.98, val_ratio=0.01, seed=42):
    if not os.path.exists(in_fp):
        return {"train": 0, "val": 0, "test": 0}
    
    with open(in_fp, encoding="utf-8") as f:
        lines = [l.strip() for l in f if l.strip()]
    
    if len(lines) == 0:
        return {"train": 0, "val": 0, "test": 0}
    
    random.seed(seed); random.shuffle(lines)
    n = len(lines)
    n_train = int(n * train_ratio); n_val = int(n * val_ratio)
    train = lines[:n_train]; val = lines[n_train:n_train + n_val]; test = lines[n_train + n_val:]
    
    with open(os.path.join(outdir, "dogri_additional_train.txt"), "w", encoding="utf-8") as ft: 
        if train: ft.write("\n".join(train) + "\n")
    with open(os.path.join(outdir, "dogri_additional_val.txt"), "w", encoding="utf-8") as fv: 
        if val: fv.write("\n".join(val) + "\n")
    with open(os.path.join(outdir, "dogri_additional_test.txt"), "w", encoding="utf-8") as ftst: 
        if test: ftst.write("\n".join(test) + "\n")
    
    return {"train": len(train), "val": len(val), "test": len(test)}

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rawdir", default="dogri_additional", help="directory with raw files (dogri_additional)")
    p.add_argument("--outdir", default="dogri_additional_clean", help="output dir for cleaned files")
    p.add_argument("--min_tokens", type=int, default=2)
    p.add_argument("--max_tokens", type=int, default=200)
    p.add_argument("--deva_threshold", type=float, default=0.50)
    p.add_argument("--allow_code_mixed", action="store_true", help="Allow code-mixed content (Dogri with some English)")
    p.add_argument("--create_both_versions", action="store_true", help="Create both pure and code-mixed versions")
    p.add_argument("--train_ratio", type=float, default=0.98)
    args = p.parse_args()

    # Determine which versions to create
    versions_to_create = []
    if args.create_both_versions:
        versions_to_create = [("pure", False), ("code_mixed", True)]
    else:
        version_name = "code_mixed" if args.allow_code_mixed else "pure"
        versions_to_create = [(version_name, args.allow_code_mixed)]

    for version_name, allow_mixed in versions_to_create:
        print(f"\n{'='*60}")
        print(f"Creating {version_name.upper()} version (allow_code_mixed={allow_mixed})")
        print(f"{'='*60}")
        
        # Adjust output directory for version
        if len(versions_to_create) > 1:
            version_outdir = os.path.join(args.outdir, version_name)
        else:
            version_outdir = args.outdir
        
        os.makedirs(version_outdir, exist_ok=True)

        # Input files in dogri_additional folder
        input_files = {
            "in22conv": "dogri_in22conv_raw.txt",
            "in22gen": "dogri_in22gen_raw.txt", 
            "indiccorpv2": "dogri_indiccorpv2_raw.txt",
            "indicvoices": "dogri_indicvoices_raw.txt",
            "rasa": "dogri_rasa_raw.txt",
            "source": "dogri_source.txt",
            "target": "dogri_target.txt"
        }
        
        # Build full paths
        raw_paths = {}
        clean_paths = {}
        for key, filename in input_files.items():
            raw_paths[key] = os.path.join(args.rawdir, filename)
            clean_filename = filename.replace("_raw.txt", "_clean.txt").replace(".txt", "_clean.txt")
            if len(versions_to_create) > 1:
                clean_filename = clean_filename.replace("_clean.txt", f"_{version_name}_clean.txt")
            clean_paths[key] = os.path.join(version_outdir, clean_filename)
        
        merged_out = os.path.join(version_outdir, f"dogri_all_additional_{version_name}_clean.txt")
        
        dedupe_set = set()
        summary = {"version": version_name, "allow_code_mixed": allow_mixed}

        print(f"Processing Dogri Additional corpus files ({version_name} version)...")
        print(f"Looking for input files in: {args.rawdir}")
        print(f"Will save cleaned files to: {version_outdir}")
        
        # Process each file individually
        for key, raw_path in raw_paths.items():
            clean_path = clean_paths[key]
            print(f"\nCleaning {key} from {raw_path}...")
            
            if os.path.exists(raw_path):
                stats = clean_and_segment_file(
                    raw_path, clean_path, dedupe_set,
                    min_tokens=args.min_tokens, 
                    max_tokens=args.max_tokens, 
                    deva_threshold=args.deva_threshold,
                    allow_code_mixed=allow_mixed
                )
                summary[f"{key}_clean"] = stats
                print(f"{key} cleaned: {stats}")
            else:
                print(f"{key} raw file not found: {raw_path}")
                summary[f"{key}_clean"] = {"kept": 0, "dropped": 0, "chars": 0, "ws_tokens": 0}

        # Merge all cleaned files
        existing_clean_files = [p for p in clean_paths.values() if os.path.exists(p)]
        merged_written = 0
        
        if existing_clean_files:
            print(f"\nMerging {len(existing_clean_files)} cleaned files into {merged_out}")
            merged_written = merge_cleaned(existing_clean_files, merged_out, set())
            summary["merged_lines"] = merged_written
            print(f"Merged lines: {merged_written}")
            
            # Compute detailed stats for each individual cleaned file
            for key, clean_path in clean_paths.items():
                if os.path.exists(clean_path):
                    file_stats = compute_basic_stats(clean_path)
                    summary[f"{key}_stats"] = file_stats
                    print(f"{key} final stats: {file_stats}")
        else:
            print("No cleaned files to merge.")
            summary["merged_lines"] = 0

        # Final merged file stats and splits
        if os.path.exists(merged_out):
            merged_stats = compute_basic_stats(merged_out)
            summary["merged_stats"] = merged_stats
            print(f"\nFinal merged stats: {merged_stats}")
            
            split_stats = write_splits(merged_out, version_outdir, train_ratio=args.train_ratio, val_ratio=0.01)
            summary["split_stats"] = split_stats
            print(f"Data splits: {split_stats}")
        else:
            summary["merged_stats"] = {}
            summary["split_stats"] = {}

        # Save summary json
        summary_path = os.path.join(version_outdir, f"clean_summary_additional_{version_name}.json")
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

        print(f"\n{version_name.upper()} version cleaning finished. Summary written to {summary_path}")
        
        # Display sample lines
        print(f"\nSample (first 10) merged lines from {version_name} version:")
        if os.path.exists(merged_out):
            with open(merged_out, encoding="utf-8") as f:
                for i, l in enumerate(f):
                    if i >= 10: break
                    print(f"{i+1:2d}: {l.strip()}")
        
        print(f"\nOutput files created in {version_outdir}:")
        for filename in os.listdir(version_outdir):
            filepath = os.path.join(version_outdir, filename)
            if os.path.isfile(filepath):
                size = os.path.getsize(filepath)
                print(f"  {filename}: {size:,} bytes")

if __name__ == "__main__":
    main()
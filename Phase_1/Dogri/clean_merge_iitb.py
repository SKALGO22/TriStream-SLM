#!/usr/bin/env python3
"""
add_iitb_to_existing.py

Process dogri_iitb.txt and merge it with existing cleaned files.
Handles <DOC_START>/<DOC_END> tags and removes non-Devanagari Indic scripts.
"""

import os, re, argparse, unicodedata, hashlib, json, random
from html import unescape

# Regexes
DEVANAGARI_RE = re.compile(r'[\u0900-\u097F]')
LATIN_RE = re.compile(r'[A-Za-z]')
URL_RE = re.compile(r'https?://\S+')
HTML_TAG_RE = re.compile(r'<[^>]+>')
MULTI_WS_RE = re.compile(r'\s+')
SENT_SPLIT_RE = re.compile(r'[।\.\?!]+')

# Document tags for IITB corpus
DOC_START_RE = re.compile(r'<DOC_START>')
DOC_END_RE = re.compile(r'<DOC_END>')

# Combined regex for all non-Devanagari Indic scripts
OTHER_INDIC_RE = re.compile(r'[\u0980-\u09FF\u0A00-\u0A7F\u0A80-\u0AFF\u0B00-\u0B7F\u0B80-\u0BFF\u0C00-\u0C7F\u0C80-\u0CFF\u0D00-\u0D7F]')

# Allowed punctuation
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
    s = s.replace("—", "-").replace("–", "-")
    return s

def remove_other_indic_scripts(s: str, allow_code_mixed: bool = False) -> str:
    """Remove non-Devanagari Indic scripts while keeping Devanagari, digits, punctuation"""
    out = []
    for ch in s:
        # Keep Devanagari block
        if '\u0900' <= ch <= '\u097F':
            out.append(ch)
            continue
        # Keep ASCII digits 0-9 and Devanagari digits  
        if '0' <= ch <= '9' or '\u0966' <= ch <= '\u096F':
            out.append(ch)
            continue
        # Keep allowed punctuation and whitespace
        if ch in ALLOWED_PUNCT or ch.isspace():
            out.append(ch)
            continue
        # For code-mixed mode, also keep Latin letters
        if allow_code_mixed and ('A' <= ch <= 'Z' or 'a' <= ch <= 'z'):
            out.append(ch)
            continue
        # Drop other Indic scripts and everything else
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

def load_existing_dedupe_set(existing_files):
    """Load existing sentences for deduplication"""
    dedupe_set = set()
    for filepath in existing_files:
        if os.path.exists(filepath):
            print(f"Loading existing sentences from {filepath} for deduplication...")
            with open(filepath, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if line:
                        dedupe_set.add(sha1(line))
    print(f"Loaded {len(dedupe_set)} existing sentences for deduplication")
    return dedupe_set

def process_iitb_document(doc_text: str, min_tokens: int, max_tokens: int, deva_threshold: float, allow_code_mixed: bool):
    """Process a single document from IITB corpus"""
    sentences = []
    
    # Normalize the document text
    s = normalize_text(doc_text)
    if not s:
        return sentences
    
    # Remove other Indic scripts (keep only Devanagari, digits, punctuation, optionally Latin)
    s_clean = remove_other_indic_scripts(s, allow_code_mixed)
    if not s_clean:
        return sentences
    
    # Check if document has enough Devanagari content after cleaning
    deva_count = len(DEVANAGARI_RE.findall(s_clean))
    if deva_count < 10:  # Minimum Devanagari characters per document
        return sentences
    
    # Segment into sentences
    sents = segment_sentences(s_clean)
    
    for sent in sents:
        sent = sent.strip()
        if not sent:
            continue
            
        toks = sent.split()
        if len(toks) < min_tokens or len(toks) > max_tokens:
            continue
            
        # Check Devanagari threshold
        sent_deva_count = len(DEVANAGARI_RE.findall(sent))
        if sent_deva_count / max(1, len(sent)) < deva_threshold:
            continue
            
        # Handle code-mixed filtering if not allowing it
        if not allow_code_mixed and LATIN_RE.search(sent):
            continue
        elif allow_code_mixed and LATIN_RE.search(sent):
            # For code-mixed: check if Latin doesn't dominate
            latin_count = len(LATIN_RE.findall(sent))
            if latin_count > sent_deva_count * 2:
                continue
        
        sentences.append(sent)
    
    return sentences

def clean_iitb_file(input_file, output_file, dedupe_set, min_tokens=2, max_tokens=200, deva_threshold=0.5, allow_code_mixed=False):
    """Clean the IITB corpus file"""
    kept = dropped = 0
    chars = 0; ws_tokens = 0
    docs_processed = 0
    
    if not os.path.exists(input_file):
        print(f"Error: Input file {input_file} not found!")
        return {"kept": 0, "dropped": 0, "chars": 0, "ws_tokens": 0, "docs_processed": 0}
    
    with open(output_file, 'w', encoding='utf-8') as fout:
        with open(input_file, encoding='utf-8') as fin:
            in_document = False
            current_doc_lines = []
            
            for raw_line in fin:
                line = raw_line.strip()
                
                # Check for document boundaries
                if DOC_START_RE.search(line):
                    in_document = True
                    current_doc_lines = []
                    continue
                    
                if DOC_END_RE.search(line):
                    if in_document and current_doc_lines:
                        # Process accumulated document lines
                        doc_text = " ".join(current_doc_lines)
                        sentences = process_iitb_document(doc_text, min_tokens, max_tokens, deva_threshold, allow_code_mixed)
                        
                        for sent in sentences:
                            key = sha1(sent)
                            if key not in dedupe_set:
                                dedupe_set.add(key)
                                fout.write(sent + "\n")
                                kept += 1
                                chars += len(sent)
                                ws_tokens += len(sent.split())
                            else:
                                # Sentence already exists
                                pass
                        
                        docs_processed += 1
                    
                    in_document = False
                    current_doc_lines = []
                    continue
                
                # Accumulate lines within document
                if in_document and line:
                    current_doc_lines.append(line)
            
            # Handle case where file doesn't end with DOC_END
            if in_document and current_doc_lines:
                doc_text = " ".join(current_doc_lines)
                sentences = process_iitb_document(doc_text, min_tokens, max_tokens, deva_threshold, allow_code_mixed)
                
                for sent in sentences:
                    key = sha1(sent)
                    if key not in dedupe_set:
                        dedupe_set.add(key)
                        fout.write(sent + "\n")
                        kept += 1
                        chars += len(sent)
                        ws_tokens += len(sent.split())
                
                docs_processed += 1
    
    return {"kept": kept, "dropped": dropped, "chars": chars, "ws_tokens": ws_tokens, "docs_processed": docs_processed}

def merge_with_existing(iitb_clean_file, existing_merged_file, new_merged_file):
    """Merge IITB cleaned file with existing merged file"""
    total_lines = 0
    
    with open(new_merged_file, 'w', encoding='utf-8') as fout:
        # First copy existing merged file
        if os.path.exists(existing_merged_file):
            with open(existing_merged_file, 'r', encoding='utf-8') as fin:
                for line in fin:
                    line = line.strip()
                    if line:
                        fout.write(line + "\n")
                        total_lines += 1
            print(f"Copied {total_lines} lines from existing merged file")
        
        # Then add IITB cleaned sentences
        if os.path.exists(iitb_clean_file):
            iitb_lines = 0
            with open(iitb_clean_file, 'r', encoding='utf-8') as fin:
                for line in fin:
                    line = line.strip()
                    if line:
                        fout.write(line + "\n")
                        total_lines += 1
                        iitb_lines += 1
            print(f"Added {iitb_lines} new lines from IITB corpus")
    
    return total_lines

def update_splits(merged_file, output_dir, train_ratio=0.98, val_ratio=0.01, seed=42):
    """Update train/val/test splits with new merged file"""
    with open(merged_file, 'r', encoding='utf-8') as f:
        lines = [l.strip() for l in f if l.strip()]
    
    if len(lines) == 0:
        return {"train": 0, "val": 0, "test": 0}
    
    random.seed(seed)
    random.shuffle(lines)
    n = len(lines)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    train = lines[:n_train]
    val = lines[n_train:n_train + n_val]
    test = lines[n_train + n_val:]
    
    # Write updated splits
    with open(os.path.join(output_dir, "dogri_additional_train.txt"), "w", encoding="utf-8") as ft: 
        if train: ft.write("\n".join(train) + "\n")
    with open(os.path.join(output_dir, "dogri_additional_val.txt"), "w", encoding="utf-8") as fv: 
        if val: fv.write("\n".join(val) + "\n")
    with open(os.path.join(output_dir, "dogri_additional_test.txt"), "w", encoding="utf-8") as ftst: 
        if test: ftst.write("\n".join(test) + "\n")
    
    return {"train": len(train), "val": len(val), "test": len(test)}

def main():
    parser = argparse.ArgumentParser(description="Add IITB corpus to existing cleaned Dogri files")
    parser.add_argument("--input_dir", default="dogri_additional", help="Directory containing dogri_iitb.txt")
    parser.add_argument("--clean_dir", default="dogri_additional_clean", help="Directory with existing cleaned files")
    parser.add_argument("--allow_code_mixed", action="store_true", help="Allow code-mixed content")
    parser.add_argument("--min_tokens", type=int, default=2, help="Minimum tokens per sentence")
    parser.add_argument("--max_tokens", type=int, default=200, help="Maximum tokens per sentence") 
    parser.add_argument("--deva_threshold", type=float, default=0.5, help="Minimum Devanagari ratio")
    args = parser.parse_args()
    
    # File paths
    iitb_input = os.path.join(args.input_dir, "dogri_iitb.txt")
    
    # Check if we have both pure and code_mixed versions or just one
    pure_dir = os.path.join(args.clean_dir, "pure")
    mixed_dir = os.path.join(args.clean_dir, "code_mixed")
    
    versions_to_process = []
    
    if os.path.exists(pure_dir) and os.path.exists(mixed_dir):
        # Both versions exist
        versions_to_process = [
            ("pure", pure_dir, False),
            ("code_mixed", mixed_dir, True)
        ]
        print("Found both pure and code_mixed versions - will process both")
    elif os.path.exists(pure_dir):
        versions_to_process = [("pure", pure_dir, False)]
        print("Found pure version only")
    elif os.path.exists(mixed_dir):
        versions_to_process = [("code_mixed", mixed_dir, True)]
        print("Found code_mixed version only")
    else:
        # Single version in main clean directory
        versions_to_process = [("main", args.clean_dir, args.allow_code_mixed)]
        print("Processing single version in main directory")
    
    # Process each version
    for version_name, clean_dir, allow_mixed in versions_to_process:
        print(f"\n{'='*50}")
        print(f"Processing {version_name.upper()} version")
        print(f"{'='*50}")
        
        # Output files for this version
        iitb_clean = os.path.join(clean_dir, f"dogri_iitb_{version_name}_clean.txt")
        existing_merged = os.path.join(clean_dir, f"dogri_all_additional_{version_name}_clean.txt")
        new_merged = os.path.join(clean_dir, f"dogri_all_additional_{version_name}_clean_with_iitb.txt")
        
        # Alternative naming if single version
        if version_name == "main":
            iitb_clean = os.path.join(clean_dir, "dogri_iitb_clean.txt")
            existing_merged = os.path.join(clean_dir, "dogri_all_additional_clean.txt")
            new_merged = os.path.join(clean_dir, "dogri_all_additional_clean_with_iitb.txt")
        
        print(f"Input IITB file: {iitb_input}")
        print(f"Output clean file: {iitb_clean}")
        print(f"Existing merged: {existing_merged}")
        print(f"New merged file: {new_merged}")
        
        # Load existing files for deduplication
        existing_files = []
        for filename in os.listdir(clean_dir):
            if filename.endswith("_clean.txt") and "iitb" not in filename:
                existing_files.append(os.path.join(clean_dir, filename))
        
        dedupe_set = load_existing_dedupe_set(existing_files)
        
        # Clean IITB file
        print(f"\nCleaning IITB corpus (allow_code_mixed={allow_mixed})...")
        iitb_stats = clean_iitb_file(
            iitb_input, iitb_clean, dedupe_set,
            min_tokens=args.min_tokens,
            max_tokens=args.max_tokens, 
            deva_threshold=args.deva_threshold,
            allow_code_mixed=allow_mixed
        )
        
        print(f"IITB cleaning results: {iitb_stats}")
        
        # Merge with existing
        print(f"\nMerging with existing files...")
        total_lines = merge_with_existing(iitb_clean, existing_merged, new_merged)
        print(f"Total lines in new merged file: {total_lines}")
        
        # Update splits
        print(f"Updating train/val/test splits...")
        split_stats = update_splits(new_merged, clean_dir)
        print(f"New split statistics: {split_stats}")
        
        # Create updated summary
        summary = {
            "version": version_name,
            "allow_code_mixed": allow_mixed,
            "iitb_processing": iitb_stats,
            "total_merged_lines": total_lines,
            "split_stats": split_stats
        }
        
        summary_file = os.path.join(clean_dir, f"iitb_integration_summary_{version_name}.json")
        if version_name == "main":
            summary_file = os.path.join(clean_dir, "iitb_integration_summary.json")
            
        with open(summary_file, 'w', encoding='utf-8') as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        
        print(f"Summary saved to: {summary_file}")
        
        # Show sample of new IITB sentences
        if os.path.exists(iitb_clean):
            print(f"\nSample IITB sentences (first 5):")
            with open(iitb_clean, 'r', encoding='utf-8') as f:
                for i, line in enumerate(f):
                    if i >= 5:
                        break
                    print(f"  {i+1}: {line.strip()}")
        
        print(f"\n{version_name.upper()} version processing complete!")

    print(f"\n{'='*50}")
    print("IITB integration completed for all versions!")
    print("Your corpus now includes the IITB-IndicMonoDoc data.")
    print(f"{'='*50}")

if __name__ == "__main__":
    main()
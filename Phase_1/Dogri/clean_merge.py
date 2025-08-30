#!/usr/bin/env python3
"""
clean_merge_dogri_v2.py

Comprehensive cleaning, segmentation, deduplication, and merging for Dogri corpus.

Inputs (default expected in rawdir):
 - dogri_raw/dogri_shrutilipi_raw.txt
 - dogri_raw/dogri_bpcc_raw.txt
 - dogri_raw/eng_bpcc_raw.txt
 - dogri_raw/dogri_fineweb_raw.txt

Outputs (in outdir):
 - dogri_shrutilipi_clean.txt
 - dogri_bpcc_clean.txt
 - eng_bpcc_clean.txt
 - dogri_fineweb_clean.txt
 - dogri_all_clean.txt
 - dogri_train.txt / dogri_val.txt / dogri_test.txt
 - clean_summary.json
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
ALLOWED_PUNCT = set(list("।.?!,:;\'\"()[]{}-–—/\\·•—"))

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

def remove_unwanted_chars_keep_digits_and_deva(s: str) -> str:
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
        # drop everything else (including Latin letters here)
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

def clean_and_segment_file(in_path: str, out_path: str, dedupe_set: set, min_tokens:int, max_tokens:int, deva_threshold:float) -> dict:
    """Clean a monolingual file: normalize, drop Latin, remove unwanted chars, segment, filter, dedupe."""
    kept = dropped = 0
    chars = 0; ws_tokens = 0
    with open(out_path + ".tmp", "w", encoding="utf-8") as fout:
        with open(in_path, encoding="utf-8") as fin:
            for raw in fin:
                s = normalize_text(raw)
                if not s:
                    dropped += 1; continue
                # drop if Latin letters present
                if LATIN_RE.search(s):
                    dropped += 1; continue
                s2 = remove_unwanted_chars_keep_digits_and_deva(s)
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

def clean_bpcc_parallel(in_dogri: str, in_eng: str, out_dogri: str, out_eng: str, dedupe_set: set, min_tokens:int, max_tokens:int, deva_threshold:float) -> dict:
    """
    Clean BPCC parallel files while maintaining alignment.
    Drops any pair if the Dogri side fails cleaning filters.
    """
    kept = dropped = 0
    chars = 0; ws_tokens = 0
    with open(out_dogri + ".tmp", "w", encoding="utf-8") as fout_d, open(out_eng + ".tmp", "w", encoding="utf-8") as fout_e:
        with open(in_dogri, encoding="utf-8") as fd, open(in_eng, encoding="utf-8") as fe:
            for dline, eline in zip(fd, fe):
                d = normalize_text(dline)
                e = normalize_text(eline)
                if not d or not e:
                    dropped += 1; continue
                # drop if Latin in Dogri line
                if LATIN_RE.search(d):
                    dropped += 1; continue
                d2 = remove_unwanted_chars_keep_digits_and_deva(d)
                if not d2:
                    dropped += 1; continue
                # segment dogri into sentences — if multiple, we align by first sentence only to keep parallelism simple
                sents = segment_sentences(d2)
                if not sents:
                    dropped += 1; continue
                # consider each sentence separately with the same English line (simple policy)
                wrote_any = False
                for sent in sents:
                    toks = sent.split()
                    if len(toks) < min_tokens or len(toks) > max_tokens:
                        continue
                    dev_count = len(DEVANAGARI_RE.findall(sent))
                    if dev_count / max(1, len(sent)) < deva_threshold:
                        continue
                    key = sha1(sent)
                    if key in dedupe_set:
                        continue
                    dedupe_set.add(key)
                    fout_d.write(sent + "\n")
                    fout_e.write(e + "\n")
                    kept += 1
                    chars += len(sent); ws_tokens += len(toks)
                    wrote_any = True
                if not wrote_any:
                    dropped += 1
    os.replace(out_dogri + ".tmp", out_dogri)
    os.replace(out_eng + ".tmp", out_eng)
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
    with open(fp, encoding="utf-8") as f:
        for l in f:
            s = l.strip()
            if not s: continue
            lines += 1; chars += len(s); ws += len(s.split())
    return {"lines": lines, "chars": chars, "ws_tokens": ws, "char_token_est": chars // 4}

def write_splits(in_fp: str, outdir: str, train_ratio=0.98, val_ratio=0.01, seed=42):
    with open(in_fp, encoding="utf-8") as f:
        lines = [l.strip() for l in f if l.strip()]
    random.seed(seed); random.shuffle(lines)
    n = len(lines)
    n_train = int(n * train_ratio); n_val = int(n * val_ratio)
    train = lines[:n_train]; val = lines[n_train:n_train + n_val]; test = lines[n_train + n_val:]
    with open(os.path.join(outdir, "dogri_train.txt"), "w", encoding="utf-8") as ft: ft.write("\n".join(train))
    with open(os.path.join(outdir, "dogri_val.txt"), "w", encoding="utf-8") as fv: fv.write("\n".join(val))
    with open(os.path.join(outdir, "dogri_test.txt"), "w", encoding="utf-8") as ftst: ftst.write("\n".join(test))
    return {"train": len(train), "val": len(val), "test": len(test)}

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rawdir", required=True, help="directory with raw files (dogri_raw)")
    p.add_argument("--outdir", default="dogri_clean", help="output dir for cleaned files")
    p.add_argument("--min_tokens", type=int, default=2)
    p.add_argument("--max_tokens", type=int, default=200)
    p.add_argument("--deva_threshold", type=float, default=0.50)
    p.add_argument("--train_ratio", type=float, default=0.98)
    args = p.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    # expected raw paths
    shr_raw = os.path.join(args.rawdir, "dogri_shrutilipi_raw.txt")
    bpcc_raw = os.path.join(args.rawdir, "dogri_bpcc_raw.txt")
    eng_raw = os.path.join(args.rawdir, "eng_bpcc_raw.txt")
    fw_raw = os.path.join(args.rawdir, "dogri_fineweb_raw.txt")

    # cleaned outputs
    shr_clean = os.path.join(args.outdir, "dogri_shrutilipi_clean.txt")
    bpcc_clean = os.path.join(args.outdir, "dogri_bpcc_clean.txt")
    eng_clean = os.path.join(args.outdir, "eng_bpcc_clean.txt")
    fw_clean = os.path.join(args.outdir, "dogri_fineweb_clean.txt")
    merged_out = os.path.join(args.outdir, "dogri_all_clean.txt")

    dedupe_set = set()
    summary = {}

    # 1) BPCC parallel cleaning (important to keep alignment)
    if os.path.exists(bpcc_raw) and os.path.exists(eng_raw):
        print("Cleaning BPCC parallel files...")
        bpcc_stats = clean_bpcc_parallel(bpcc_raw, eng_raw, bpcc_clean, eng_clean, dedupe_set,
                                        min_tokens=args.min_tokens, max_tokens=args.max_tokens, deva_threshold=args.deva_threshold)
        summary["bpcc_clean"] = bpcc_stats
        print("BPCC cleaned:", bpcc_stats)
    else:
        print("BPCC raw parallel files not found, skipping BPCC cleaning.")
        summary["bpcc_clean"] = {"kept":0,"dropped":0}

    # 2) Shrutilipi
    if os.path.exists(shr_raw):
        print("Cleaning Shrutilipi...")
        shr_stats = clean_and_segment_file(shr_raw, shr_clean, dedupe_set,
                                           min_tokens=args.min_tokens, max_tokens=args.max_tokens, deva_threshold=args.deva_threshold)
        summary["shrutilipi_clean"] = shr_stats
        print("Shrutilipi cleaned:", shr_stats)
    else:
        print("Shrutilipi raw not found:", shr_raw)
        summary["shrutilipi_clean"] = {"kept":0,"dropped":0}

    # 3) FineWeb
    if os.path.exists(fw_raw):
        print("Cleaning FineWeb...")
        fw_stats = clean_and_segment_file(fw_raw, fw_clean, dedupe_set,
                                          min_tokens=args.min_tokens, max_tokens=args.max_tokens, deva_threshold=args.deva_threshold)
        summary["fineweb_clean"] = fw_stats
        print("FineWeb cleaned:", fw_stats)
    else:
        print("FineWeb raw not found:", fw_raw)
        summary["fineweb_clean"] = {"kept":0,"dropped":0}

    # 4) Merge cleaned files (use bpcc_clean, shr_clean, fw_clean if exist)
        # 4) Merge cleaned files (use bpcc_clean, shr_clean, fw_clean if exist)
    inputs = [bpcc_clean, shr_clean, fw_clean]
    existing = [p for p in inputs if os.path.exists(p)]
    merged_written = 0
    if existing:
        print("Merging cleaned files into", merged_out)
        merged_written = merge_cleaned(existing, merged_out, set())
        summary["merged_lines"] = merged_written
        print("Merged lines:", merged_written)
    else:
        print("No cleaned inputs to merge.")
        summary["merged_lines"] = 0

    # 5) Stats & splits
    if os.path.exists(merged_out):
        merged_stats = compute_basic_stats(merged_out)
        summary["merged_stats"] = merged_stats
        split_stats = write_splits(merged_out, args.outdir, train_ratio=args.train_ratio, val_ratio=0.01)
        summary["split_stats"] = split_stats
    else:
        summary["merged_stats"] = {}
        summary["split_stats"] = {}

    # save summary json
    with open(os.path.join(args.outdir, "clean_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("Cleaning finished. Summary written to", os.path.join(args.outdir, "clean_summary.json"))
    print("Sample (first 20) merged lines:")
    if os.path.exists(merged_out):
        with open(merged_out, encoding="utf-8") as f:
            for i, l in enumerate(f):
                if i >= 20: break
                print(l.strip())

if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
download_dogri_sources.py

Download three Dogri sources and save as raw text files:
 - Shrutilipi (ai4bharat/Shrutilipi) -> dogri_shrutilipi_raw.txt
 - BPCC subsets (ai4bharat/BPCC: bpcc-seed-latest, bpcc-seed-v1, daily) -> dogri_bpcc_raw.txt & eng_bpcc_raw.txt
 - FineWeb2 (HuggingFaceFW/fineweb) -> dogri_fineweb_raw.txt

Features:
 - Uses Hugging Face token (env HUGGINGFACE_HUB_TOKEN or --hf_token).
 - Shrutilipi: tries safe in-memory extraction (remove audio columns) then falls back
   to downloading parquet/jsonl files and reading them with pyarrow/pandas (avoids torchcodec/ffmpeg).
 - BPCC: streams selected subsets, extracts English<->Dogri pairs (handles either direction).
 - FineWeb2: streams and samples lines where lang == 'doi_deva'.
 - Writes a download_summary.json in output dir with counts and file paths.

Requirements:
 pip install datasets huggingface-hub pyarrow pandas tqdm
(If you only run the primary Shrutilipi path and it works, pyarrow/pandas are optional,
 but they are required for the fallback path.)
"""

import os
import argparse
import hashlib
import json
from html import unescape
from tqdm.auto import tqdm

# HF libs
from datasets import load_dataset
from datasets import features as ds_features
from huggingface_hub import HfApi, hf_hub_download

# Optional heavy readers (used in fallback)
try:
    import pyarrow.parquet as pq
    import pandas as pd
except Exception:
    pq = None
    pd = None

# ---------------------------
# Small helpers
# ---------------------------
def _clean_line_light(s: str) -> str:
    if s is None:
        return ""
    s = unescape(str(s))
    # simple cleaning: strip HTML tags/URLs and collapse whitespace
    import re
    s = re.sub(r'<[^>]+>', ' ', s)
    s = re.sub(r'https?://\S+', ' ', s)
    s = re.sub(r'\s+', ' ', s)
    return s.strip()

def _sha1(s: str) -> str:
    return hashlib.sha1(s.encode('utf-8')).hexdigest()

# ---------------------------
# Fallback: read data files directly (parquet/jsonl)
# ---------------------------
def _extract_shrutilipi_via_files(out_path, hf_token=None, config_name="dogri",
                                  repo_id="ai4bharat/Shrutilipi", max_examples=None):
    """
    Download parquet/jsonl files from the dataset repo and read them with pyarrow/pandas.
    This avoids the datasets formatting layer (which may import torchcodec/audio).
    """
    if pq is None or pd is None:
        raise RuntimeError("pyarrow and pandas are required for the Shrutilipi file-based fallback. Install them with: pip install pyarrow pandas")

    api = HfApi()
    files = api.list_repo_files(repo_id, token=hf_token)
    # Prefer files under the config folder if present
    candidates = [f for f in files if f.endswith((".parquet", ".parquet.gz", ".jsonl", ".ndjson", ".json")) and (f.startswith(config_name + "/") or "/" not in f)]
    if not candidates:
        candidates = [f for f in files if f.endswith((".parquet", ".parquet.gz", ".jsonl", ".ndjson", ".json"))]
    if not candidates:
        raise RuntimeError(f"No parquet/json files found in {repo_id}. Files: {files[:50]}")

    written = 0
    with open(out_path, "w", encoding="utf-8") as out_f:
        for fname in candidates:
            try:
                local_path = hf_hub_download(repo_id=repo_id, filename=fname, token=hf_token)
            except Exception as e:
                print(f"  download failed for {fname}: {e}")
                continue

            # parquet path
            if fname.endswith((".parquet", ".parquet.gz")):
                try:
                    pf = pq.ParquetFile(local_path)
                    for batch in pf.iter_batches(batch_size=4096):
                        df = batch.to_pandas()
                        for _, row in df.iterrows():
                            for k in ("text","transcript","utterance","clean_text","sentence","content","caption"):
                                if k in row and pd.notna(row[k]) and isinstance(row[k], str) and row[k].strip():
                                    out_f.write(_clean_line_light(row[k]).replace("\n"," ") + "\n")
                                    written += 1
                                    break
                            if max_examples and written >= max_examples:
                                print("Reached max_examples (parquet fallback).")
                                return out_path, written
                except Exception as e:
                    # fallback pandas read
                    try:
                        df = pd.read_parquet(local_path, engine="pyarrow")
                        for _, row in df.iterrows():
                            for k in ("text","transcript","utterance","clean_text","sentence","content","caption"):
                                if k in row and pd.notna(row[k]) and isinstance(row[k], str) and row[k].strip():
                                    out_f.write(_clean_line_light(row[k]).replace("\n"," ") + "\n")
                                    written += 1
                                    break
                            if max_examples and written >= max_examples:
                                return out_path, written
                    except Exception as e2:
                        print(f"  parquet read failed for {local_path}: {e2}")
                        continue

            # jsonl / ndjson / json path
            elif fname.endswith((".jsonl", ".ndjson", ".json")):
                try:
                    with open(local_path, encoding='utf-8') as fin:
                        for line in fin:
                            if not line.strip(): continue
                            try:
                                obj = json.loads(line)
                            except Exception:
                                # if it's a single huge JSON array, attempt to parse as JSON once:
                                try:
                                    obj = json.loads(line)
                                except Exception:
                                    continue
                            if isinstance(obj, list):
                                for rec in obj:
                                    if isinstance(rec, dict):
                                        for k in ("text","transcript","utterance","clean_text","sentence","content","caption"):
                                            if k in rec and isinstance(rec[k], str) and rec[k].strip():
                                                out_f.write(_clean_line_light(rec[k]).replace("\n"," ") + "\n")
                                                written += 1
                                                break
                                        if max_examples and written >= max_examples:
                                            return out_path, written
                            elif isinstance(obj, dict):
                                for k in ("text","transcript","utterance","clean_text","sentence","content","caption"):
                                    if k in obj and isinstance(obj[k], str) and obj[k].strip():
                                        out_f.write(_clean_line_light(obj[k]).replace("\n"," ") + "\n")
                                        written += 1
                                        break
                                if max_examples and written >= max_examples:
                                    return out_path, written
                except Exception as e:
                    print(f"  json read failed for {local_path}: {e}")
                    continue
            else:
                # skip unknown file types
                continue

            if max_examples and written >= max_examples:
                break

    return out_path, written

# ---------------------------
# Primary Shrutilipi extractor (safe path)
# ---------------------------
def extract_shrutilipi(out_path, hf_token=None, config_name="dogri", split="train", max_examples=None):
    """
    Extract textual lines from ai4bharat/Shrutilipi safely:
     - Loads the dataset (non-streaming if possible) so we can inspect features.
     - Detects and removes Audio columns to avoid audio decoding.
     - Detects a text-like column (heuristics).
     - Writes light-cleaned, deduplicated lines to out_path.
     - Falls back to _extract_shrutilipi_via_files() on audio-decoding errors.
    """
    print("Loading Shrutilipi dataset (safe extractor). Token provided:", bool(hf_token))
    try:
        # try with config then without
        try:
            ds = load_dataset("ai4bharat/Shrutilipi", config_name, split=split, token=hf_token)
        except Exception:
            ds = load_dataset("ai4bharat/Shrutilipi", split=split, token=hf_token)

        # inspect features for Audio columns and remove them
        audio_cols = [name for name, feat in ds.features.items() if isinstance(feat, ds_features.Audio)]
        if not audio_cols:
            audio_cols = [name for name, feat in ds.features.items() if "audio" in str(feat).lower() or "audio" in name.lower()]
        if audio_cols:
            print("Found audio columns; removing to avoid audio decoding:", audio_cols)
            try:
                ds = ds.remove_columns(audio_cols)
            except Exception as e:
                print("Warning: remove_columns failed:", e)

        # get text-like columns
        text_cols = []
        for name, feat in ds.features.items():
            try:
                if isinstance(feat, ds_features.Value) and getattr(feat, "dtype", None) == "string":
                    text_cols.append(name)
            except Exception:
                if "string" in str(feat).lower() or "utf8" in str(feat).lower():
                    text_cols.append(name)

        print("Detected text-like columns:", text_cols)
        preferred_names = ["text", "transcript", "sentence", "utt", "utterance", "translation", "clean_text", "content", "caption"]
        chosen_column = None
        for p in preferred_names:
            for c in text_cols:
                if p in c.lower():
                    chosen_column = c
                    break
            if chosen_column:
                break
        if not chosen_column and text_cols:
            chosen_column = text_cols[0]

        if not chosen_column:
            raise RuntimeError("No text-like column found in Shrutilipi dataset features: " + ", ".join(ds.features.keys()))

        print("Using text column:", chosen_column)
        seen = set()
        written = 0
        skipped_empty = 0
        with open(out_path + ".tmp", "w", encoding="utf-8") as fout:
            for i, rec in enumerate(ds):
                if max_examples and written >= max_examples:
                    break
                try:
                    val = rec[chosen_column]
                except Exception:
                    val = rec if isinstance(rec, str) else None
                if val is None:
                    continue
                if isinstance(val, list):
                    val = " ".join([str(x) for x in val if x])
                else:
                    val = str(val)
                val = _clean_line_light(val)
                if not val:
                    skipped_empty += 1
                    continue
                h = _sha1(val)
                if h in seen:
                    continue
                seen.add(h)
                fout.write(val + "\n")
                written += 1
                if written % 1000 == 0:
                    print(f"  Written {written} lines... (processed {i+1} examples)")
        os.replace(out_path + ".tmp", out_path)
        print(f"Done. Wrote {written} unique cleaned lines to {out_path} (skipped empty: {skipped_empty}).")
        return out_path, written

    except Exception as e:
        msg = str(e).lower()
        print("Primary Shrutilipi extraction failed:", e)
        # detect likely audio/torchcodec/ffmpeg issue and use file-level fallback
        if any(k in msg for k in ("torchcodec", "libtorchcodec", "ffmpeg", "libavutil", "could not load libtorchcodec")):
            print("Detected audio native-lib error. Falling back to file-download + parquet/jsonl reader.")
        else:
            print("Falling back to file-download + parquet/jsonl reader due to unexpected error.")
        return _extract_shrutilipi_via_files(out_path, hf_token=hf_token, config_name=config_name, max_examples=max_examples)

# ---------------------------
# BPCC extractor (streams selected subsets)
# ---------------------------
def extract_bpcc(out_dogri, out_eng, hf_token=None, subsets=None, max_pairs=None):
    """
    Stream BPCC subsets and write parallel dogri & english files.
    subsets: list like ['bpcc-seed-latest','bpcc-seed-v1','daily']
    """
    if subsets is None:
        subsets = ["bpcc-seed-latest", "bpcc-seed-v1", "daily"]
    print("Processing BPCC subsets:", subsets)
    kept = 0
    seen = set()
    with open(out_dogri, "w", encoding="utf-8") as fout_d, open(out_eng, "w", encoding="utf-8") as fout_e:
        for subset in subsets:
            print(" -> attempting subset:", subset)
            try:
                ds = load_dataset("ai4bharat/BPCC", subset, split="doi_Deva", streaming=True, token=hf_token)
            except Exception as e:
                print(f"   could not load subset {subset}: {e}")
                continue
            for rec in ds:
                sl = (rec.get("src_lang") or "").strip().lower()
                tl = (rec.get("tgt_lang") or "").strip().lower()
                src = (rec.get("src") or "").strip()
                tgt = (rec.get("tgt") or "").strip()
                eng, dgo = None, None
                if sl == "eng_latn" and tl == "doi_deva":
                    eng, dgo = src, tgt
                elif sl == "doi_deva" and tl == "eng_latn":
                    eng, dgo = tgt, src
                if eng and dgo:
                    key = hashlib.sha1(dgo.encode("utf-8")).hexdigest()
                    if key in seen:
                        continue
                    seen.add(key)
                    fout_d.write(dgo + "\n")
                    fout_e.write(eng + "\n")
                    kept += 1
                if max_pairs and kept >= max_pairs:
                    break
            print(f"   subset {subset} done. kept so far: {kept}")
            if max_pairs and kept >= max_pairs:
                break
    print(f"BPCC: wrote {kept} pairs -> {out_dogri}, {out_eng}")
    return out_dogri, out_eng, kept

# ---------------------------
# FineWeb2 extractor (streaming sample)
# ---------------------------

def extract_fineweb2(out_path: str, hf_token: str = None, config_name: str = "doi_Deva", sample_limit: int = None):
    """
    Stream HuggingFaceFW/fineweb-2 with config 'doi_Deva' and write Dogri lines to out_path.

    Args:
      out_path: path to write lines (one sentence/doc per line).
      hf_token: Hugging Face token string (or None to rely on env HUGGINGFACE_HUB_TOKEN / CLI login).
      config_name: dataset config to load (default "doi_Deva").
      sample_limit: optional cap on number of lines to write (useful for quick testing).

    Returns:
      tuple: (out_path, lines_written)
    """
    # safety: ensure output directory exists
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

    print(f"[FineWeb2] streaming HuggingFaceFW/fineweb-2 config={config_name}  token_provided={bool(hf_token)}")
    # load streaming dataset (use use_auth_token to pass the token string)
    ds = load_dataset("HuggingFaceFW/fineweb-2", config_name, split="train", streaming=True, token=hf_token)

    # heuristic list of fields that often contain the textual content
    text_fields = ("text", "content", "clean_text", "body", "html_text", "article", "content_text")

    written = 0
    with open(out_path + ".tmp", "w", encoding="utf-8") as fout:
        for i, rec in enumerate(ds):
            # rec may be a string, dict, or have nested fields; be defensive
            txt = None
            try:
                if isinstance(rec, dict):
                    # If the record is already filtered to doi_Deva by config, we can skip lang checks.
                    # Try common text fields:
                    for f in text_fields:
                        v = rec.get(f)
                        if isinstance(v, str) and v.strip():
                            txt = v
                            break
                    # fallback: some records keep text under 'text' nested or as a list; handle common cases
                    if txt is None:
                        # some records may have a 'text' list
                        v = rec.get("text")
                        if isinstance(v, list) and v:
                            # join list elements if they are strings
                            txt = " ".join([str(x) for x in v if isinstance(x, str) and x.strip()])
                        # if still None, try 'content' key variants
                        if not txt:
                            for k, v in rec.items():
                                if isinstance(v, str) and len(v) > 20:  # prefer longer string fields
                                    txt = v
                                    break
                elif isinstance(rec, str):
                    txt = rec
                else:
                    # unknown type -> stringified fallback
                    txt = str(rec)
            except Exception:
                # defensive fallback: stringifying the whole record
                try:
                    txt = str(rec)
                except Exception:
                    txt = None

            if not txt:
                continue

            # light sanitization
            txt = unescape(txt).strip()
            if not txt:
                continue

            # write and count
            fout.write(txt.replace("\n", " ").strip() + "\n")
            written += 1

            # stop if reached sample limit
            if sample_limit and written >= sample_limit:
                break

            # optional progress print every 10k writes
            if written % 10000 == 0:
                print(f"[FineWeb2] written {written} lines (processed {i+1} records)")

    os.replace(out_path + ".tmp", out_path)
    print(f"[FineWeb2] Done. Wrote {written} lines -> {out_path}")
    return out_path, written

# ---------------------------
# Main CLI flow
# ---------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", default="dogri_raw", help="output dir for raw files")
    parser.add_argument("--hf_token", default=None, help="Hugging Face token (or set HUGGINGFACE_HUB_TOKEN env)")
    parser.add_argument("--sample_fineweb", type=int, default=50000, help="max FineWeb lines to sample")
    parser.add_argument("--max_bpcc_pairs", type=int, default=None, help="global cap for BPCC pairs")
    parser.add_argument("--shrutilipi_max", type=int, default=None, help="max examples to extract from Shrutilipi")
    args = parser.parse_args()

    hf_token = args.hf_token or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    os.makedirs(args.outdir, exist_ok=True)

    shr_out = os.path.join(args.outdir, "dogri_shrutilipi_raw.txt")
    bpcc_dgo = os.path.join(args.outdir, "dogri_bpcc_raw.txt")
    bpcc_eng = os.path.join(args.outdir, "eng_bpcc_raw.txt")
    fineweb_out = os.path.join(args.outdir, "dogri_fineweb_raw.txt")

    summary = {}

    # Shrutilipi
    try:
        s_path, s_count = extract_shrutilipi(shr_out, hf_token=hf_token, config_name="dogri", split="train", max_examples=args.shrutilipi_max)
        summary["shrutilipi_lines"] = s_count
        summary["shrutilipi_path"] = s_path
    except Exception as e:
        print("Shrutilipi extraction failed entirely:", e)
        summary["shrutilipi_lines"] = 0
        summary["shrutilipi_path"] = None

    # BPCC
    try:
        b_path, e_path, b_count = extract_bpcc(bpcc_dgo, bpcc_eng, hf_token=hf_token, subsets=["bpcc-seed-latest","bpcc-seed-v1","daily"], max_pairs=args.max_bpcc_pairs)
        summary["bpcc_pairs"] = b_count
        summary["bpcc_dogri_path"] = b_path
        summary["bpcc_eng_path"] = e_path
    except Exception as e:
        print("BPCC extraction failed:", e)
        summary["bpcc_pairs"] = 0

    # FineWeb (optional)
    try:
        fw_path, fw_count = extract_fineweb2(fineweb_out, hf_token=hf_token, sample_limit=args.sample_fineweb)
        summary["fineweb_lines"] = fw_count
        summary["fineweb_path"] = fw_path
    except Exception as e:
        print("FineWeb extraction failed:", e)
        summary["fineweb_lines"] = 0
        summary["fineweb_path"] = None

    # Write summary
    with open(os.path.join(args.outdir, "download_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("Download summary written to", os.path.join(args.outdir, "download_summary.json"))
    print("Summary:", json.dumps(summary, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Profile Medium articles CSV (sample) and write meta_summary.csv

Usage: python3 scripts/profile_dataset.py --nrows 50000
"""
import os
import argparse
import pandas as pd
from collections import Counter

OUT_DIR = "data/processed"


def safe_makedirs(path):
    os.makedirs(path, exist_ok=True)


def top_tags(series, top_k=20):
    counter = Counter()
    for item in series.dropna():
        # assume tags comma-separated
        parts = [t.strip() for t in str(item).split(",") if t.strip()]
        counter.update(parts)
    return counter.most_common(top_k)


def profile(df):
    report = {}
    report['rows'] = len(df)
    for col in df.columns:
        report[f'missing_{col}'] = int(df[col].isna().sum())
    # duplicates
    if 'url' in df.columns:
        report['duplicate_urls'] = int(df.duplicated(subset=['url']).sum())
    if 'title' in df.columns:
        report['duplicate_titles'] = int(df.duplicated(subset=['title']).sum())
    # text length
    if 'text' in df.columns:
        lengths = df['text'].astype(str).str.len()
        report['text_len_min'] = int(lengths.min())
        report['text_len_q25'] = int(lengths.quantile(0.25))
        report['text_len_median'] = int(lengths.median())
        report['text_len_mean'] = float(lengths.mean())
        report['text_len_q75'] = int(lengths.quantile(0.75))
        report['text_len_max'] = int(lengths.max())
        report['short_text_count_<200chars'] = int((lengths < 200).sum())
    # timestamp parsing
    if 'timestamp' in df.columns:
        parsed = pd.to_datetime(df['timestamp'], errors='coerce')
        report['timestamp_parsed_ok'] = int(parsed.notna().sum())
        report['timestamp_parsed_bad'] = int(parsed.isna().sum())
    # top authors
    if 'authors' in df.columns:
        authors = df['authors'].dropna().astype(str)
        report['top_authors'] = authors.value_counts().head(10).to_dict()
    # top tags
    if 'tags' in df.columns:
        report['top_tags'] = dict(top_tags(df['tags'], top_k=30))
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--file', default='data/raw/medium_articles.csv')
    parser.add_argument('--nrows', type=int, default=50000)
    parser.add_argument('--out', default=OUT_DIR)
    args = parser.parse_args()

    safe_makedirs(args.out)

    try:
        df = pd.read_csv(args.file, nrows=args.nrows, low_memory=False)
    except Exception as e:
        print("Error reading CSV. If pandas is not installed, run: pip3 install -r requirements.txt")
        raise

    report = profile(df)

    # write meta summary
    meta_path = os.path.join(args.out, 'meta_summary.csv')
    # flatten report for CSV
    flat = {}
    for k, v in report.items():
        if isinstance(v, dict):
            for kk, vv in v.items():
                flat[f"{k}__{kk}"] = vv
        else:
            flat[k] = v

    pd.DataFrame([flat]).to_csv(meta_path, index=False)
    print(f"Wrote summary to {meta_path}")

    # write some dirty samples: missing text, bad timestamps, duplicates
    samples = []
    if 'text' in df.columns:
        samples.append(df[df['text'].isna()].head(50))
    if 'timestamp' in df.columns:
        parsed = pd.to_datetime(df['timestamp'], errors='coerce')
        samples.append(df[parsed.isna()].head(50))
    if 'url' in df.columns:
        dup_mask = df.duplicated(subset=['url'], keep=False)
        samples.append(df[dup_mask].head(100))

    if samples:
        dirty = pd.concat(samples)
        dirty_path = os.path.join(args.out, 'dirty_samples.csv')
        dirty.to_csv(dirty_path, index=False)
        print(f"Wrote dirty samples to {dirty_path}")

    # save a small cleaned sample for EDA
    sample_out = os.path.join(args.out, 'cleaned_sample.csv')
    df.sample(n=min(1000, len(df))).to_csv(sample_out, index=False)
    print(f"Wrote sample to {sample_out}")


if __name__ == '__main__':
    main()

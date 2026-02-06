"""Streaming/batched cleaning for Medium articles CSV

Usage examples:
python3 src/cleaning.py --file data/raw/medium_articles.csv --nrows 50000 --chunksize 10000 --out data/processed/cleaned_parquet
"""
import os
import argparse
import re
import hashlib
from typing import Optional
import pandas as pd
from bs4 import BeautifulSoup

DEFAULT_CONFIG = {
    'min_text_len': 200,
    'lowercase': True,
    'remove_urls': True,
    'remove_emails': True,
    'strip_html': True,
    'drop_short': True,
}

URL_RE = re.compile(r'https?://\S+|www\.\S+')
EMAIL_RE = re.compile(r'\S+@\S+')
NON_PRINTABLE_RE = re.compile(r'[\x00-\x08\x0B-\x0C\x0E-\x1F]')


def clean_text(text: Optional[str], cfg=DEFAULT_CONFIG) -> str:
    if pd.isna(text):
        return ''
    t = str(text)
    if cfg.get('strip_html', True):
        t = BeautifulSoup(t, 'html.parser').get_text(separator=' ')
    if cfg.get('remove_urls', True):
        t = URL_RE.sub(' ', t)
    if cfg.get('remove_emails', True):
        t = EMAIL_RE.sub(' ', t)
    # remove non-printable/control chars
    t = NON_PRINTABLE_RE.sub(' ', t)
    # normalize whitespace
    t = re.sub(r'\s+', ' ', t).strip()
    if cfg.get('lowercase', True):
        t = t.lower()
    return t


def title_hash(title: Optional[str]) -> str:
    if pd.isna(title):
        return ''
    return hashlib.sha1(str(title).encode('utf-8')).hexdigest()


def process_chunk(df: pd.DataFrame, cfg=DEFAULT_CONFIG, seen_urls=None):
    df = df.copy()
    df['text_clean'] = df.get('text', '').apply(lambda x: clean_text(x, cfg))
    df['title_clean'] = df.get('title', '').astype(str).apply(lambda x: clean_text(x, cfg))
    df['title_hash'] = df['title_clean'].apply(title_hash)
    # attempt timestamp parsing
    if 'timestamp' in df.columns:
        df['timestamp_parsed'] = pd.to_datetime(df['timestamp'], errors='coerce')
    # dedupe by URL or title hash if asked
    if seen_urls is None:
        seen_urls = set()
    # filter duplicates in this chunk by URL and across previously seen URLs
    def keep_row(row):
        url = row.get('url', '')
        if pd.notna(url) and url:
            if url in seen_urls:
                return False
            seen_urls.add(url)
        # else dedupe by title hash
        th = row.get('title_hash', '')
        # allow duplicates for empty title
        return True

    if 'url' in df.columns:
        df = df[~df['url'].duplicated(keep='first')]
    # drop very short articles if configured
    if cfg.get('drop_short', True) and 'text_clean' in df.columns:
        df = df[df['text_clean'].str.len() >= cfg.get('min_text_len', 200)]
    # keep only relevant columns
    keep_cols = [c for c in ['title', 'title_clean', 'title_hash', 'text', 'text_clean', 'url', 'authors', 'timestamp', 'timestamp_parsed', 'tags'] if c in df.columns]
    return df[keep_cols], seen_urls


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--file', default='data/raw/medium_articles.csv')
    parser.add_argument('--nrows', type=int, default=None)
    parser.add_argument('--chunksize', type=int, default=10000)
    parser.add_argument('--out', default='data/processed/cleaned_parquet')
    parser.add_argument('--sample_out', default='data/processed/cleaned_sample.csv')
    parser.add_argument('--min_text_len', type=int, default=200)
    args = parser.parse_args()

    cfg = DEFAULT_CONFIG.copy()
    cfg['min_text_len'] = args.min_text_len

    os.makedirs(args.out, exist_ok=True)
    sample_rows = []
    seen_urls = set()
    reader = pd.read_csv(args.file, chunksize=args.chunksize, nrows=args.nrows, low_memory=False)
    written = 0
    for i, chunk in enumerate(reader):
        cleaned_chunk, seen_urls = process_chunk(chunk, cfg=cfg, seen_urls=seen_urls)
        if len(cleaned_chunk) == 0:
            continue
        # write chunk parquet
        chunk_path = os.path.join(args.out, f'cleaned_part_{i:04d}.parquet')
        try:
            cleaned_chunk.to_parquet(chunk_path, index=False)
        except Exception:
            # fallback to CSV if parquet not available
            chunk_path = chunk_path.replace('.parquet', '.csv')
            cleaned_chunk.to_csv(chunk_path, index=False)
        written += len(cleaned_chunk)
        # collect a few sample rows for quick EDA
        if len(sample_rows) < 1000:
            sample_rows.append(cleaned_chunk.sample(n=min(200, len(cleaned_chunk))) if len(cleaned_chunk)>0 else cleaned_chunk)
        print(f"Processed chunk {i}, wrote {len(cleaned_chunk)} rows to {chunk_path}")
    # write sample
    if sample_rows:
        sample_df = pd.concat(sample_rows).head(1000)
        sample_df.to_csv(args.sample_out, index=False)
        print(f"Wrote cleaned sample to {args.sample_out}")
    print(f"Total cleaned rows written (approx): {written}")


if __name__ == '__main__':
    main()

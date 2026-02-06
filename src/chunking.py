"""Chunk cleaned articles into fixed-size chunks with overlap.

Usage:
python3 src/chunking.py --input data/processed/cleaned_all.parquet --out data/processed/chunks.parquet --max_words 400 --overlap 50 --sample 1000
"""
from pathlib import Path
import argparse
import pandas as pd
import re
import uuid


def split_words(text, max_words=400, overlap=50):
    words = text.split()
    chunks = []
    i = 0
    n = len(words)
    while i < n:
        chunk_words = words[i:i+max_words]
        chunks.append(' '.join(chunk_words))
        i += max_words - overlap
    return chunks


def process(input_path, out_path, max_words=400, overlap=50, sample=None):
    df = pd.read_parquet(input_path)
    if sample is not None:
        df = df.head(sample)
    rows = []
    for idx, row in df.iterrows():
        text = row.get('text_clean') or row.get('text') or ''
        if not text or not isinstance(text, str):
            continue
        chunks = split_words(text, max_words=max_words, overlap=overlap)
        for pos, c in enumerate(chunks):
            rows.append({
                'chunk_id': str(uuid.uuid4()),
                'source_idx': idx,
                'url': row.get('url', ''),
                'title': row.get('title', ''),
                'chunk_text': c,
                'word_count': len(c.split()),
                'pos': pos,
            })
    out_df = pd.DataFrame(rows)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(out_path, index=False)
    print(f'Wrote {len(out_df)} chunks to {out_path}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', default='data/processed/cleaned_all.parquet')
    parser.add_argument('--out', default='data/processed/chunks.parquet')
    parser.add_argument('--max_words', type=int, default=400)
    parser.add_argument('--overlap', type=int, default=50)
    parser.add_argument('--sample', type=int, default=None)
    args = parser.parse_args()
    process(args.input, args.out, args.max_words, args.overlap, args.sample)

#!/usr/bin/env python3
"""Compute embeddings for chunk file using `src.embeddings.get_embeddings`.

Usage:
source .env
PYTHONPATH="." python3 scripts/compute_embeddings.py --chunks data/processed/chunks_sample.parquet --out data/processed/chunk_embeddings_sample.parquet --batch 100
"""
import os
import argparse
import pandas as pd
from math import ceil

from src.embeddings import get_embeddings


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--chunks', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--batch', type=int, default=100)
    parser.add_argument('--sample', type=int, default=None)
    args = parser.parse_args()

    df = pd.read_parquet(args.chunks)
    if args.sample is not None:
        df = df.head(args.sample)
    texts = df['chunk_text'].astype(str).tolist()
    ids = df['chunk_id'].astype(str).tolist()
    metadatas = df[['url','title','pos','word_count']].to_dict(orient='records')

    all_vecs = []
    n = len(texts)
    if n == 0:
        print('No texts to embed')
        return
    print(f'Embedding {n} texts in batches of {args.batch}...')
    for i in range(0, n, args.batch):
        batch = texts[i:i+args.batch]
        vecs = get_embeddings(batch)
        all_vecs.extend(vecs)
        print(f'  processed {i+len(batch)}/{n}')

    df_out = df.copy()
    df_out['embedding'] = all_vecs
    df_out.to_parquet(args.out, index=False)
    print(f'Wrote embeddings to {args.out} (rows={len(df_out)})')

if __name__ == '__main__':
    main()

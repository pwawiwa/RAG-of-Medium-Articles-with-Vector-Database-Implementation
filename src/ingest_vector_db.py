"""Ingest chunk embeddings into Chroma (local) collection.

Usage:
python3 src/ingest_vector_db.py --chunks data/processed/chunks.parquet --collection medium_articles --sample 1000
"""
import argparse
from pathlib import Path
import pandas as pd
from src.embeddings import get_embeddings

try:
    import chromadb
    from chromadb.config import Settings
except Exception:
    chromadb = None


def ingest(chunks_path, collection_name='medium_articles', persist_dir='data/vector_db', sample=None):
    df = pd.read_parquet(chunks_path)
    if sample is not None:
        df = df.head(sample)
    texts = df['chunk_text'].astype(str).tolist() if 'chunk_text' in df.columns else []
    ids = df['chunk_id'].astype(str).tolist()
    metadatas = df[['url', 'title', 'pos', 'word_count']].to_dict(orient='records')

    # If precomputed embeddings are present, use them; otherwise call get_embeddings
    if 'embedding' in df.columns:
        vectors = df['embedding'].tolist()
    else:
        vectors = get_embeddings(texts)

    if chromadb is None:
        raise SystemExit('chromadb not installed. Install via requirements and try again.')

    # Use a persistent Chroma client if a persist directory was provided.
    if persist_dir:
        client = chromadb.PersistentClient(path=persist_dir)
    else:
        client = chromadb.Client()

    try:
        collection = client.get_collection(name=collection_name)
    except Exception:
        collection = client.create_collection(name=collection_name)

    collection.add(ids=ids, embeddings=vectors, metadatas=metadatas, documents=texts)
    # If using PersistentClient, data is saved to `persist_dir`.
    print(f'Ingested {len(ids)} vectors into collection {collection_name} (persist_dir={persist_dir})')
    print(f'Ingested {len(ids)} vectors into collection {collection_name} at {persist_dir}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--chunks', required=True)
    parser.add_argument('--collection', default='medium_articles')
    parser.add_argument('--persist', default='data/vector_db')
    parser.add_argument('--sample', type=int, default=None)
    args = parser.parse_args()
    ingest(args.chunks, args.collection, args.persist, args.sample)

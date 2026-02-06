"""Retriever using local Chroma collection."""
from typing import List

try:
    import chromadb
    from chromadb.config import Settings
except Exception:
    chromadb = None


def retrieve(query: str = None, query_embedding: list = None, collection_name='medium_articles', k=5, persist_dir: str = None) -> List[dict]:
    if chromadb is None:
        raise SystemExit('chromadb not installed')
    # choose persistent client if persist_dir provided
    if persist_dir:
        client = chromadb.PersistentClient(path=persist_dir)
    else:
        client = chromadb.Client()

    try:
        collection = client.get_collection(collection_name)
    except Exception:
        raise SystemExit(f'Collection {collection_name} not found')

    if query_embedding is not None:
        results = collection.query(query_embeddings=[query_embedding], n_results=k)
    else:
        results = collection.query(query_texts=[query], n_results=k)
    # results has 'documents','metadatas','distances','ids'
    out = []
    for i in range(len(results['ids'][0])):
        out.append({
            'id': results['ids'][0][i],
            'document': results['documents'][0][i],
            'metadata': results['metadatas'][0][i],
            'distance': results['distances'][0][i] if 'distances' in results else None,
        })
    return out

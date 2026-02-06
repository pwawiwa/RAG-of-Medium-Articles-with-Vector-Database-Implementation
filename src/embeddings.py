"""Embeddings helper: uses OpenAI if `OPENAI_API_KEY` env set, otherwise returns random vectors for testing."""
import os
import numpy as np

try:
    # new OpenAI python client exposes an `OpenAI` class
    from openai import OpenAI
    openai = OpenAI()
except Exception:
    try:
        import openai as openai_legacy
        openai = openai_legacy
    except Exception:
        openai = None

EMBED_DIM = 1536


def get_embeddings(texts):
    """Return list of vectors (list of list[float]) for given texts."""
    if os.getenv('OPENAI_API_KEY') and openai is not None:
        model = os.getenv('OPENAI_EMBEDDING_MODEL', 'text-embedding-3-small')
        # new client: openai.embeddings.create(...)
        try:
            resp = openai.embeddings.create(model=model, input=texts)
            # resp.data is a list of objects with 'embedding'
            vectors = [getattr(r, 'embedding', None) or r['embedding'] for r in resp.data]
            return vectors
        except Exception:
            # try legacy interface
            try:
                resp = openai.Embedding.create(model=model, input=texts)
                vectors = [r['embedding'] for r in resp['data']]
                return vectors
            except Exception:
                raise
    else:
        # fallback: deterministic random vectors (seeded) for testing
        rng = np.random.default_rng(42)
        vecs = rng.standard_normal((len(texts), EMBED_DIM)).tolist()
        return vecs

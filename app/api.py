"""Simple FastAPI app for RAG demo.

Run: uvicorn app.api:app --reload --port 8000
"""
from fastapi import FastAPI
from pydantic import BaseModel
from src.retriever import retrieve
import os

try:
    import openai
except Exception:
    openai = None

app = FastAPI()

class Query(BaseModel):
    q: str
    k: int = 5

@app.post('/query')
async def query(q: Query):
    hits = retrieve(q.q, k=q.k)
    # build context
    context = '\n\n'.join([f"Source: {h['metadata'].get('url','')}\n{h['document']}" for h in hits])
    # if OpenAI is available, call ChatCompletion
    if os.getenv('OPENAI_API_KEY') and openai is not None:
        system = "You are an assistant that uses retrieved contexts to answer queries. Cite sources by URL."
        prompt = f"{system}\n\nContext:\n{context}\n\nQuestion: {q.q}\nAnswer:" 
        resp = openai.ChatCompletion.create(model=os.getenv('OPENAI_COMPLETION_MODEL','gpt-4o-mini'), messages=[{"role":"user","content":prompt}], max_tokens=512)
        answer = resp['choices'][0]['message']['content']
        return {'answer': answer, 'hits': hits}
    else:
        # fallback: return contexts for user to inspect
        return {'answer': None, 'hits': hits, 'context': context}

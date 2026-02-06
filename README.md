RAG Pipeline from Medium Articles

Overview
- Clean Medium articles CSV, chunk text, compute OpenAI embeddings, store in vector DB, build RAG demo.

Quick status
- Raw rows: 11,140,808
- Sample cleaning: 50k rows -> ~48,040 kept (~96.1%)
- Current sample embeddings produced: `data/processed/chunk_embeddings_sample.parquet` (1,710 rows)

Cost estimate for full dataset (config assumptions below)

Assumptions
- Cleaned articles estimated: 11,140,808 * 0.9608 ≈ 10,704,088 articles
- Chunking: `max_words=400`, `overlap=50` → average chunks per article ≈ 2
- Total estimated chunks ≈ 21,408,176
- Tokens per chunk estimate: 400 words ≈ 533 tokens
- Total input tokens ≈ 21,408,176 * 533 ≈ 11,410,558,000 tokens (~11.41B tokens)
- Embedding dimension: 1536 → storage ≈ 1536*4 bytes ≈ 6,144 bytes per vector → ~131.5 GB total for embeddings

Cost scenarios (price per 1k tokens)
- Low ($0.0004 / 1k): ~$4,564
- Mid ($0.0015 / 1k): ~$17,116
- High ($0.006 / 1k): ~$68,463

Notes
- Prices above are example rates; check your OpenAI account pricing for exact numbers.
- Also budget for retrieval infrastructure, redundancy, and vector DB storage/indexing overhead (count ~1.5x-3x embeddings size depending on index type).

How to run the demo locally
1. Create `.env` with `OPENAI_API_KEY=sk-...` and optional `OPENAI_EMBEDDING_MODEL`.
2. Install dependencies:

```bash
python3 -m pip install -r requirements.txt
```

3. Compute embeddings for your chunks (sample):

```bash
set -a && source .env && set +a
PYTHONPATH="." python3 scripts/compute_embeddings.py --chunks data/processed/chunks_sample.parquet --out data/processed/chunk_embeddings_sample.parquet --batch 50
```

4. Ingest precomputed embeddings into Chroma (in-memory demo):

```bash
PYTHONPATH="." python3 src/ingest_vector_db.py --chunks data/processed/chunk_embeddings_sample.parquet --collection medium_articles_real
```

5. Run the Streamlit demo:

```bash
streamlit run app/streamlit_app.py
```

Next steps
- Persist vector DB or deploy a managed vector DB (Pinecone/Weaviate).
- Run full-chunking/embedding pipeline with batching and cost monitoring (I can provide an automated job script).
- Create evaluation notebook and demo dashboard.

Demo example:
<img width="1211" height="757" alt="image" src="https://github.com/user-attachments/assets/a9f7dfc9-109f-4e5b-b404-dc1451cebd7d" />

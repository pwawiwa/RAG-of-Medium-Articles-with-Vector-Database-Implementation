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

Demo example (interactive run)

Query: "what is bitcoin"

Top retrieved chunks (sample):

1. **Source:** https://blog.bitgo.com/24-major-businesses-accepting-bitcoin-crypto-payments-edf8ab0d7c7e — score: 1.104

	though we are only several months into the year, bitcoin has already had a groundbreaking 2021. endorsements from prominent figures in the financial world, increased institutional investment, and tesla investing $1.5 billion into bitcoin have all enhanced the digital asset’s legitimacy...

2. **Source:** https://danielburrus.medium.com/beyond-bitcoin-the-future-of-blockchain-technology-906eec6a37d4 — score: 1.184

	bitcoins were introduced in 2009 to great fanfare. although there had been predecessors, bitcoins were framed as the first form of cyber currency... blockchains is a system of decentralized transaction records. this means a transaction is created without any input from a controlling entity.

Answer (synthesized by OpenAI using retrieved contexts):

> Bitcoin is a form of digital currency that was introduced in 2009 and is notable for being the first widely-recognized cyber currency. It operates on a blockchain technology, which is a decentralized system that records transactions without input from a controlling entity. This technology employs cryptography for security and maintains a transparent ledger of all transactions visible to all users on the network. While Bitcoin has faced challenges in achieving widespread use, it has laid the groundwork for over 100 other cryptocurrencies and has seen increased legitimacy through endorsements and institutional investment, such as Tesla's significant investment in Bitcoin in 2021. Bitcoin represents not just a digital currency but also a significant shift in how financial transactions can occur globally, as it continues to grow in acceptance and usage by various businesses and consumers.

You can reproduce this example by running the Streamlit demo and entering the query `what is bitcoin` — the app will show retrieved sources and synthesize an answer when `OPENAI_API_KEY` is present.

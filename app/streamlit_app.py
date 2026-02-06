import sys
from pathlib import Path
project_root = str(Path(__file__).resolve().parents[1])
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import streamlit as st
from src.embeddings import get_embeddings
from src.retriever import retrieve
import os
import dotenv
dotenv.load_dotenv()
try:
    from openai import OpenAI
    openai_client = OpenAI()
except Exception:
    openai_client = None

st.set_page_config(page_title='RAG Demo', layout='wide')
st.title('RAG Demo — Medium Articles')

query = st.text_input('Enter a question or search phrase')
k = st.slider('Number of results', 1, 10, 5)

if st.button('Search') and query:
    with st.spinner('Retrieving...'):
        # compute query embedding using OpenAI if available
        qvec = get_embeddings([query])[0]
        persist_dir = os.getenv('CHROMA_PERSIST_DIR', 'data/vector_db_real')
        try:
            hits = retrieve(query_embedding=qvec, collection_name=os.getenv('CHROMA_COLLECTION','medium_articles_real'), k=k, persist_dir=persist_dir)
        except Exception as e:
            st.error(f'Error retrieving: {e}')
            hits = []

    if hits:
        for i, h in enumerate(hits):
            md = h.get('metadata', {})
            st.markdown(f"**{i+1}. Source:** {md.get('url','-')} — **score**: {h.get('distance')}")
            st.write(h.get('document'))
            if st.checkbox(f"Show metadata {i+1}"):
                st.json(md)
        # build RAG prompt and call OpenAI to synthesize answer if available
        if openai_client is not None and os.getenv('OPENAI_API_KEY'):
            with st.spinner('Generating answer with OpenAI...'):
                system = "You are an assistant that answers questions using the provided context. Cite sources by URL."
                context = "\n\n".join([f"Source: {h['metadata'].get('url','')}\n{h['document']}" for h in hits])
                messages = [
                    {"role": "system", "content": system},
                    {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}\nAnswer:"}
                ]
                try:
                    resp = openai_client.chat.completions.create(model=os.getenv('OPENAI_COMPLETION_MODEL','gpt-4o-mini'), messages=messages, max_tokens=512)
                    answer = resp.choices[0].message.content
                    st.subheader('Answer')
                    st.write(answer)
                except Exception as e:
                    st.error(f'OpenAI completion failed: {e}')
    else:
        st.write('No results')

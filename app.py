import os

import streamlit as st
from dotenv import load_dotenv

from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_pinecone import PineconeVectorStore

load_dotenv()

PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME")
NEBIUS_API_KEY = os.getenv("NEBIUS_API_KEY")
NEBIUS_BASE_URL = os.getenv("NEBIUS_BASE_URL")

st.title("🧘 Yoga Knowledge Assistant")

question = st.text_input("Ask a yoga question")

if question:

    embeddings = OpenAIEmbeddings(
        model="Qwen/Qwen3-Embedding-8B",
        api_key=NEBIUS_API_KEY,
        base_url=NEBIUS_BASE_URL,
        check_embedding_ctx_length=False,
    )

    vectorstore = PineconeVectorStore(
        index_name=PINECONE_INDEX_NAME,
        embedding=embeddings,
    )

    docs = vectorstore.similarity_search(question, k=3)

    context = "\n\n".join(
        [doc.page_content for doc in docs]
    )

    llm = ChatOpenAI(
        model="openai/gpt-oss-120b",
        api_key=NEBIUS_API_KEY,
        base_url=NEBIUS_BASE_URL,
        temperature=0,
    )

    prompt = f"""
Answer the user's question ONLY using the context below.
If the context lists specific poses, include all specific poses found in the retrieved context.
Do not omit items that appear in the context.
If the answer is not in the context, say:
'I could not find this information in the yoga knowledge base.'

Context:
{context}

Question:
{question}
"""

    response = llm.invoke(prompt)

    st.subheader("Answer")
    st.write(response.content)

    st.subheader("Sources")
   
    sources = sorted(
        set(doc.metadata["source"] for doc in docs)
    )
    st.write(f"{len(sources)} source documents retrieved")
    for source in sources:
        st.write(source)

    with st.expander("Retrieved Chunks"):
        for i, doc in enumerate(docs, start=1):
            st.markdown(f"### Chunk {i}")
            st.write(doc.page_content)
# Yoga Knowledge Assistant

A Retrieval-Augmented Generation (RAG) application that answers yoga-related questions using a custom yoga knowledge base.

## Project Overview

The Yoga Knowledge Assistant allows users to ask questions about yoga poses, mobility exercises, stress relief, and beginner yoga sequences.

The application uses a RAG architecture, where relevant information is first retrieved from a custom knowledge base and then provided to a large language model to generate grounded responses.

## Technology Stack

* Streamlit – User Interface
* LangChain – RAG workflow orchestration
* Pinecone – Vector database for semantic search
* Nebius AI Studio – Embedding model and Large Language Model hosting
* Python – Application development

## How It Works

1. User enters a question in the Streamlit application.
2. The question is converted into a vector embedding.
3. Pinecone retrieves the most relevant document chunks.
4. Retrieved chunks are sent to the language model as context.
5. The model generates an answer based on the retrieved information.
6. The application displays the answer, source documents, and retrieved chunks.

## Project Files

```text
app.py          # Streamlit application
ingest.py       # Loads documents and stores embeddings in Pinecone
data/           # Yoga knowledge documents
requirements.txt
README.md
```

## Setup

Install dependencies:

```bash
uv pip install -r requirements.txt
```

Create a `.env` file with:

```env
PINECONE_API_KEY=
PINECONE_INDEX_NAME=
NEBIUS_API_KEY=
NEBIUS_BASE_URL=
```

## Load Documents into Pinecone

```bash
python ingest.py
```

## Run the Application

```bash
streamlit run app.py
```

## Example Questions

* What poses help lower back pain?
* What poses help shoulder mobility?
* What yoga poses reduce stress?
* Give me a beginner yoga sequence.

## Key Learning

This project provided hands-on experience with embeddings, vector databases, semantic search, prompt engineering, and Retrieval-Augmented Generation (RAG). One key observation was that retrieval quality improves significantly when the knowledge base contains focused documents for the user's question.

## Author

Sangeetha Arun

Mastering Agentic AI – Week 2 Project

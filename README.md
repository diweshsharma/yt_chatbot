# YouTube Transcript RAG Chatbot (Cross-Lingual)

A Retrieval-Augmented Generation (RAG) pipeline that answers questions about a YouTube video by retrieving relevant chunks from its transcript — even when the transcript and the user's question are in different languages.

## How It Works

1. **Transcript Fetching** — Pulls the transcript for a given YouTube video ID using `youtube-transcript-api`.
2. **Chunking** — Splits the transcript into overlapping chunks (`chunk_size=1000`, `chunk_overlap=200`) using `RecursiveCharacterTextSplitter`.
3. **Embedding + Vector Store** — Embeds chunks with `BAAI/bge-small-en-v1.5` (via `HuggingFaceEmbeddings`) and stores them in a FAISS vector index.
4. **Query Translation** — Since the transcript may be in a different language than the user's question, the question is first translated into the transcript's language (using a sample of the transcript as context) before retrieval, so semantic search matches correctly.
5. **Retrieval** — The translated query retrieves the top 4 most relevant chunks from FAISS.
6. **Answer Generation** — The original (untranslated) question + retrieved context are passed to the LLM, which is instructed to answer in the same language as the user's original question.

The whole flow is built with LangChain Expression Language (LCEL) using `RunnableParallel` / `RunnableLambda` / `RunnablePassthrough`.

## Architecture

```
Video ID
   │
   ▼
Transcript (Document)
   │
   ▼
Text Splitter → Chunks
   │
   ▼
HuggingFace Embeddings → FAISS Vector Store → Retriever (k=4)

User Question
   │
   ├─► [Translate to transcript language] ─► Retriever ─► Context
   │
   └─────────────────────────────► Prompt (context + original question) ─► LLM ─► Answer
```

## Tech Stack

- **LangChain** — orchestration (prompts, runnables, chains)
- **Groq** — LLM inference (`llama-3.3-70b-versatile`)
- **HuggingFace** — embeddings (`BAAI/bge-small-en-v1.5`)
- **FAISS** — vector similarity search
- **youtube-transcript-api** — transcript fetching

## Requirements

```
langchain
langchain-huggingface
langchain-community
langchain-text-splitters
langchain-core
youtube-transcript-api
faiss-cpu
python-dotenv
sentence-transformers
```

You'll also need a Groq API key.

## Setup

1. Clone/download this project.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Create a `.env` file in the project root:
   ```
   GROQ_API_KEY=your_groq_api_key_here
   ```
4. (Optional) Update the `video_id` and `languages` in `load_youtube_transcript()` to point to a different video / transcript language.

## Usage

Run the script directly:

```bash
python model.py
```

By default it loads the transcript for a hardcoded video ID, asks `"what is retriever"`, and prints the model's answer.

To ask your own question, edit the `question` variable at the bottom of the script:

```python
question = 'your question here'
response = chain2.invoke(question)
print(response)
```

## Notes / Known Limitations

- Currently hardcoded to a single `video_id` — no CLI/UI input yet.
- `languages=["hi"]` assumes a Hindi transcript by default; change this per video.
- No conversation memory — each run is a single-turn Q&A.
- No error handling for videos without a transcript in the requested language.

## Possible Improvements

- Accept video ID / URL and question as CLI or Streamlit inputs.
- Add conversation memory for multi-turn chat.
- Support multiple videos / persistent vector store instead of rebuilding FAISS on every run.
- Add caching for transcripts and embeddings.

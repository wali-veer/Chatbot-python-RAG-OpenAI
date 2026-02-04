
# PDF RAG Chatbot (Python + LangChain + OpenAI)

Browser-based chatbot that lets users upload PDFs and ask questions about them using a Retrieval-Augmented Generation (RAG) pipeline.

## Features
- PDF upload
- Semantic search
- FAISS vector database
- GPT-4o powered responses
- Hallucination-controlled prompt
- Streamlit UI

## Architecture
PDF → Text Extraction → Chunking → Embeddings → FAISS → Retrieval → Prompt → LLM → Response

## Setup

```bash
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Set API key:

Linux/macOS:
export OPENAI_API_KEY="sk-xxx"

Windows:
setx OPENAI_API_KEY "sk-xxx"

Run:

```bash
streamlit run chatBot.py 
```

## License
MIT

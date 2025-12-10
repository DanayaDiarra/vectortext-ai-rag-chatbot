# VectorText.AI RAG Chatbot

A multi-page Streamlit application for document processing and intelligent search using RAG (Retrieval-Augmented Generation) with YandexGPT.

## Features
- 📄 Extract text from various document formats
- 🔍 Semantic search using FAISS vector database  
- 💬 Chat interface with document context
- 🎨 Modern glassmorphism UI design

## Setup

1. Clone the repository:
```bash
git clone https://github.com/DanayaDiarra/vectortext-ai-rag-chatbot.git
cd vectortext-ai-rag-chatbot
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Configure Yandex Cloud:
   - Copy `apicreds.example.json` to `apicreds.json`
   - Edit with your actual Yandex Cloud API key and folder ID
   - Copy `config.example.json` to `config.json`

4. Run the application:
```bash
streamlit run Main_page.py
```

## Project Structure
- `Main_page.py` - Main Streamlit app entry point
- `pages/` - Multi-page application modules
- `apicreds.example.json` - Template for API credentials
- `config.example.json` - Template for configuration

## Pages
1. **Extract Texts** - Process and extract text from documents
2. **Texts Search** - Chat with your documents using RAG

## Security Note
- API credentials are excluded via `.gitignore`
- Never commit `apicreds.json` or `config.json` with real values
- Use example files as templates

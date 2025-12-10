# VectorText.AI RAG Chatbot - Project Structure

## Directory Structure
```
vectortext-ai-rag-chatbot/
├── Main_page.py              # Main Streamlit application
├── README.md                 # Project documentation
├── requirements.txt          # Python dependencies
├── .gitignore               # Git ignore rules
├── apicreds.example.json    # API credentials template
├── config.example.json      # Configuration template
├── pages/                   # Streamlit multi-page modules
│   ├── 1_Extract_texts.py   # Document extraction page
│   └── 2_Texts_search.py    # RAG search and chat page
├── docs/                    # Documentation files
└── images/                  # Images for documentation
```

## File Descriptions
- `Main_page.py`: Entry point with navigation to pages
- `pages/1_Extract_texts.py\**: Extract and process documents
- `pages/2_Texts_search.py`: Chat interface with RAG functionality
- `apicreds.example.json`: Template for Yandex Cloud credentials
- `config.example.json\**: Application configuration template

## Local Files (Not in Git)
- `apicreds.json`: Actual API credentials (DO NOT COMMIT)
- `config.json`: Actual configuration (DO NOT COMMIT)
- `data/`: Uploaded documents (local storage)
- `faiss_index/\**: FAISS vector database (local storage)
```

#!/usr/bin/env python
# coding: utf-8

import os
import json
import streamlit as st
from pathlib import Path
import tempfile
import shutil
import time
from typing import List
import numpy as np

# Correct LangChain imports
try:
    from langchain_community.embeddings.yandex import YandexGPTEmbeddings
    from langchain_community.chat_models import ChatYandexGPT
    from langchain_core.prompts import PromptTemplate
    from langchain_core.runnables import RunnablePassthrough
    from langchain_core.output_parsers import StrOutputParser
    from langchain_community.vectorstores import FAISS
    from langchain_community.document_loaders import PyMuPDFLoader
    from langchain.schema import Document
    
    # Try different import paths for text splitter
    try:
        from langchain_text_splitters import RecursiveCharacterTextSplitter
        TEXT_SPLITTER_AVAILABLE = True
    except ImportError:
        try:
            from langchain.text_splitter import RecursiveCharacterTextSplitter
            TEXT_SPLITTER_AVAILABLE = True
        except ImportError:
            TEXT_SPLITTER_AVAILABLE = False
            st.warning("Text splitter not available, using simple splitter")
            
except ImportError as e:
    st.error(f"Missing LangChain dependencies: {e}")
    st.info("Please run: pip install langchain langchain-community langchain-core faiss-cpu PyMuPDF")
    st.stop()

# Apple-style blur effects with background image
st.markdown("""
<style>
    /* ... (keep all CSS styles the same) ... */
</style>
""", unsafe_allow_html=True)

st.set_page_config(
    page_title="VectorText.AI - RAG Chatbot",
    page_icon="💬",
    layout="wide"
)

# Header with glass effect
st.markdown('<h1 class="main-header">🤖 VectorText.AI RAG Chatbot</h1>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Intelligent Document Search with YandexGPT</p>', unsafe_allow_html=True)

# Sidebar configuration
st.sidebar.markdown("""
<div style="background: rgba(255,255,255,0.1); backdrop-filter: blur(20px); border-radius: 16px; padding: 1.5rem; border: 1px solid rgba(255,255,255,0.2);">
    <h3 style="color: white; margin-bottom: 1rem; text-align: center;">⚙️ RAG Configuration</h3>
</div>
""", unsafe_allow_html=True)

st.sidebar.success('Configure your chatbot parameters below')

def read_json(file_path):
    """Read JSON configuration file"""
    try:
        with open(file_path, 'r', encoding='utf-8') as file:
            return json.load(file)
    except FileNotFoundError:
        st.error(f"Configuration file {file_path} not found!")
        return {}
    except json.JSONDecodeError:
        st.error(f"Invalid JSON in {file_path}!")
        return {}

class SimpleTextSplitter:
    """Simple text splitter without external dependencies"""
    
    def __init__(self, chunk_size=1000, chunk_overlap=200):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
    
    def split_text(self, text):
        """Split text into chunks"""
        chunks = []
        start = 0
        
        while start < len(text):
            # Find the end of the chunk
            end = start + self.chunk_size
            
            # If we're at the end, add the final chunk
            if end >= len(text):
                chunks.append(text[start:])
                break
            
            # Try to find a good break point (sentence or paragraph)
            # Look for paragraph breaks first
            paragraph_break = text.rfind('\n\n', start, end)
            if paragraph_break != -1 and paragraph_break > start + 100:
                end = paragraph_break
            else:
                # Look for sentence breaks
                sentence_break = max(text.rfind('. ', start, end),
                                    text.rfind('? ', start, end),
                                    text.rfind('! ', start, end))
                if sentence_break != -1 and sentence_break > start + 100:
                    end = sentence_break + 1
                else:
                    # Look for space break
                    space_break = text.rfind(' ', start, end)
                    if space_break != -1 and space_break > start + 100:
                        end = space_break
            
            chunks.append(text[start:end].strip())
            start = end - self.chunk_overlap if end - self.chunk_overlap > start else end
        
        return chunks
    
    def split_documents(self, documents):
        """Split documents into chunks"""
        all_chunks = []
        for doc in documents:
            chunks = self.split_text(doc.page_content)
            for chunk in chunks:
                new_doc = Document(
                    page_content=chunk,
                    metadata=doc.metadata.copy()
                )
                all_chunks.append(new_doc)
        return all_chunks

def load_documents_simple(data_path):
    """
    Improved document loader with better PDF handling
    """
    docs = []
    
    if not os.path.exists(data_path):
        return docs
    
    # Walk through directory
    for root, dirs, files in os.walk(data_path):
        for file in files:
            file_path = os.path.join(root, file)
            
            try:
                # Handle .txt files
                if file.lower().endswith('.txt'):
                    with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                        text = f.read()
                        if text.strip():
                            docs.append(Document(
                                page_content=text,
                                metadata={"source": file_path, "type": "txt", "filename": file}
                            ))
                
                # Handle .pdf files
                elif file.lower().endswith('.pdf'):
                    try:
                        loader = PyMuPDFLoader(file_path)
                        pdf_docs = loader.load()
                        # Add metadata to identify the file
                        for i, doc in enumerate(pdf_docs):
                            doc.metadata.update({
                                "source": file_path,
                                "type": "pdf", 
                                "filename": file,
                                "page": i + 1
                            })
                        docs.extend(pdf_docs)
                    except Exception as e:
                        st.warning(f"Could not load PDF {file}: {str(e)}")
                        # Try fallback extraction with PyMuPDF directly
                        try:
                            import fitz
                            pdf_doc = fitz.open(file_path)
                            full_text = ""
                            for page_num, page in enumerate(pdf_doc):
                                text = page.get_text()
                                if text.strip():
                                    docs.append(Document(
                                        page_content=text,
                                        metadata={
                                            "source": file_path,
                                            "type": "pdf_fallback",
                                            "filename": file,
                                            "page": page_num + 1
                                        }
                                    ))
                                    full_text += text + "\n\n"
                            
                            # Also add the full document
                            if full_text.strip():
                                docs.append(Document(
                                    page_content=full_text,
                                    metadata={
                                        "source": file_path,
                                        "type": "pdf_full",
                                        "filename": file
                                    }
                                ))
                            pdf_doc.close()
                        except Exception as e2:
                            st.error(f"Fallback PDF extraction failed for {file}: {str(e2)}")
            
            except Exception as e:
                st.warning(f"Error loading {file}: {str(e)}")
    
    return docs

def clear_faiss_index():
    """Clear FAISS index to force rebuild"""
    FAISS_INDEX_PATH = "./faiss_index"
    if os.path.exists(FAISS_INDEX_PATH):
        try:
            shutil.rmtree(FAISS_INDEX_PATH)
            return True
        except:
            # Try removing individual files
            try:
                for file in os.listdir(FAISS_INDEX_PATH):
                    os.remove(os.path.join(FAISS_INDEX_PATH, file))
                os.rmdir(FAISS_INDEX_PATH)
                return True
            except:
                return False
    return True

@st.cache_resource(show_spinner=False)
def initialize_embeddings(api_creds):
    """Initialize YandexGPT embeddings"""
    try:
        embeddings = YandexGPTEmbeddings(
            api_key=api_creds['api_key'],
            folder_id=api_creds['folder_id']
        )
        return embeddings
    except Exception as e:
        st.error(f"Failed to initialize embeddings: {str(e)}")
        return None

def debug_vectorstore(vectorstore):
    """Debug function to check vectorstore type and contents"""
    if vectorstore is None:
        return "Vectorstore is None"
    
    debug_info = f"Vectorstore type: {type(vectorstore)}\n"
    
    if isinstance(vectorstore, dict):
        debug_info += "Vectorstore is a dictionary!\n"
        debug_info += f"Dictionary keys: {list(vectorstore.keys())}\n"
        return debug_info
    
    try:
        # Check if it's a FAISS vectorstore
        if hasattr(vectorstore, 'index'):
            debug_info += f"Has 'index' attribute: Yes\n"
            if hasattr(vectorstore.index, 'ntotal'):
                debug_info += f"Number of vectors: {vectorstore.index.ntotal}\n"
        
        if hasattr(vectorstore, 'docstore'):
            debug_info += f"Has 'docstore' attribute: Yes\n"
            if hasattr(vectorstore.docstore, '_dict'):
                debug_info += f"Number of documents: {len(vectorstore.docstore._dict)}\n"
        
        if hasattr(vectorstore, 'similarity_search'):
            debug_info += "Has 'similarity_search' method: Yes\n"
            
            # Test similarity search
            try:
                test_results = vectorstore.similarity_search("test", k=1)
                debug_info += f"Test similarity search returned {len(test_results)} results\n"
            except Exception as e:
                debug_info += f"Test similarity search failed: {str(e)}\n"
        
        return debug_info
        
    except Exception as e:
        return f"Error debugging vectorstore: {str(e)}"

def create_vectorstore_safely(docs, embeddings):
    """Create FAISS vectorstore safely with debugging"""
    if not docs:
        st.error("No documents provided!")
        return None
    
    try:
        # Split documents into chunks
        if TEXT_SPLITTER_AVAILABLE:
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=800,  # Smaller chunks
                chunk_overlap=100,
                length_function=len,
                separators=["\n\n", "\n", ". ", " ", ""]
            )
        else:
            text_splitter = SimpleTextSplitter(
                chunk_size=800,
                chunk_overlap=100
            )
        
        splits = text_splitter.split_documents(docs)
        if not splits:
            st.error("No text chunks created after splitting!")
            return None
        
        st.info(f"Created {len(splits)} text chunks from {len(docs)} documents")
        
        # Use a simpler approach - create embeddings slowly
        texts = [doc.page_content for doc in splits]
        
        # Create embeddings with rate limiting
        all_embeddings = []
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        # Process texts in small batches with delays
        batch_size = 3  # Very small batch size to avoid rate limits
        delay_seconds = 0.2  # 200ms delay between batches
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            
            # Update progress
            progress = min(100, int((i + len(batch)) / len(texts) * 100))
            progress_bar.progress(progress / 100)
            status_text.text(f"Creating embeddings: {i + len(batch)}/{len(texts)} chunks")
            
            try:
                batch_embeddings = embeddings.embed_documents(batch)
                all_embeddings.extend(batch_embeddings)
                
                # Small delay to avoid rate limiting
                if i + batch_size < len(texts):
                    time.sleep(delay_seconds)
                    
            except Exception as e:
                st.warning(f"Error in batch {i//batch_size + 1}: {str(e)}")
                # Create dummy embeddings for failed batch
                dummy_embedding = [0.0] * 256  # YandexGPT embeddings are 256-dimensional
                all_embeddings.extend([dummy_embedding] * len(batch))
        
        # Final progress update
        progress_bar.progress(1.0)
        status_text.text(f"Created {len(all_embeddings)} embeddings")
        
        if len(all_embeddings) != len(splits):
            st.error(f"Mismatch: {len(all_embeddings)} embeddings for {len(splits)} chunks!")
            return None
        
        # Create FAISS index
        try:
            st.info("Creating FAISS index...")
            vectorstore = FAISS.from_embeddings(
                text_embeddings=list(zip(texts, all_embeddings)),
                embedding=embeddings,
                metadatas=[doc.metadata for doc in splits]
            )
            
            st.success(f"✅ FAISS index created successfully")
            return vectorstore
            
        except Exception as e:
            st.error(f"Error creating FAISS index: {str(e)}")
            return None
            
    except Exception as e:
        st.error(f"Error in create_vectorstore_safely: {str(e)}")
        import traceback
        st.error(f"Traceback: {traceback.format_exc()}")
        return None

def initialize_faiss_vectorstore():
    """
    Vectorstore database initialization with FAISS.
    """
    # Read API credentials
    API_CREDS = read_json(file_path='apicreds.json')
    APP_CONFIG = read_json(file_path='config.json')
    
    if not API_CREDS or 'api_key' not in API_CREDS or 'folder_id' not in API_CREDS:
        st.error("API credentials not found or incomplete in apicreds.json!")
        st.info("Please create apicreds.json with your Yandex Cloud API key and folder_id")
        return None, None
    
    # Set data paths
    DATA_PATH = f"{APP_CONFIG.get('imgs_path', './data')}/rag"
    FAISS_INDEX_PATH = "./faiss_index"
    
    # Create data directory if it doesn't exist
    os.makedirs(DATA_PATH, exist_ok=True)
    
    # Initialize embeddings
    with st.spinner('🔧 Initializing YandexGPT embeddings...'):
        embeddings = initialize_embeddings(API_CREDS)
        if not embeddings:
            return None, None
    
    # Check if FAISS index already exists
    if os.path.exists(FAISS_INDEX_PATH) and os.path.exists(os.path.join(FAISS_INDEX_PATH, "index.faiss")):
        with st.spinner('📂 Loading existing FAISS index...'):
            try:
                vectorstore = FAISS.load_local(
                    FAISS_INDEX_PATH, 
                    embeddings, 
                    allow_dangerous_deserialization=True
                )
                
                # Debug: Check what was loaded
                debug_info = debug_vectorstore(vectorstore)
                with st.expander("🔍 Vectorstore Debug Info", expanded=False):
                    st.text(debug_info)
                
                if isinstance(vectorstore, dict):
                    st.warning("⚠️ Loaded vectorstore is a dictionary, not a FAISS object. Creating new index...")
                    clear_faiss_index()
                else:
                    st.success("✅ FAISS index loaded successfully")
                    return vectorstore, API_CREDS
                    
            except Exception as e:
                st.warning(f"Could not load FAISS index: {str(e)}. Creating new index...")
                clear_faiss_index()
    
    # Load documents
    with st.spinner('📄 Loading documents...'):
        docs = load_documents_simple(DATA_PATH)
        
        if not docs:
            # No documents found - create minimal sample
            st.warning("No documents found. Creating minimal sample...")
            sample_docs = [
                ("sample_minimal.txt", 
                 """This is a minimal sample document for testing the RAG system.
                 
                 To use this system effectively, upload your own documents (PDF or TXT files)
                 using the upload section on the right."""),
            ]
            
            # Create sample documents
            for filename, content in sample_docs:
                filepath = os.path.join(DATA_PATH, filename)
                with open(filepath, 'w', encoding='utf-8') as f:
                    f.write(content)
            
            # Reload documents
            docs = load_documents_simple(DATA_PATH)
            st.success("✅ Created minimal sample document")
    
    if not docs:
        st.error("No documents could be loaded. Please check your data directory.")
        return None, API_CREDS
    
    st.info(f"📚 Loaded {len(docs)} documents")
    
    # Create vectorstore
    with st.spinner('🏗️ Creating FAISS vector store (this may take a while)...'):
        vectorstore = create_vectorstore_safely(docs, embeddings)
        
        if vectorstore:
            # Debug the created vectorstore
            debug_info = debug_vectorstore(vectorstore)
            with st.expander("🔍 Created Vectorstore Debug Info", expanded=False):
                st.text(debug_info)
            
            # Save the index
            try:
                os.makedirs(FAISS_INDEX_PATH, exist_ok=True)
                vectorstore.save_local(FAISS_INDEX_PATH)
                
                # Verify it was saved correctly
                if os.path.exists(os.path.join(FAISS_INDEX_PATH, "index.faiss")):
                    st.success(f"✅ FAISS index saved successfully")
                else:
                    st.warning("⚠️ FAISS index files not found after saving")
                
                return vectorstore, API_CREDS
            except Exception as e:
                st.error(f"Error saving FAISS index: {str(e)}")
                return vectorstore, API_CREDS  # Still return the vectorstore even if saving fails
        else:
            st.error("❌ Failed to create FAISS index")
            return None, API_CREDS

def get_rag_chain(vectorstore, template, temperature, k_max, api_creds):
    """
    RAG initialization with input parameters.
    """
    if not vectorstore:
        st.error("Vectorstore not initialized!")
        return None
    
    # Debug: Check vectorstore type
    if isinstance(vectorstore, dict):
        st.error("❌ Vectorstore is a dictionary, not a FAISS object!")
        st.info("Please rebuild the knowledge base using the 'Rebuild Knowledge Base' button")
        return None
    
    try:
        # Create retriever from vectorstore
        retriever = vectorstore.as_retriever(
            search_kwargs={"k": k_max}
        )
        
        # Create prompt template
        prompt = PromptTemplate(
            template=template,
            input_variables=["context", "question"]
        )
        
        # Create YandexGPT LLM
        llm = ChatYandexGPT(
            api_key=api_creds['api_key'],
            folder_id=api_creds['folder_id'],
            temperature=temperature,
            max_tokens=500
        )
        
        # Create RAG chain
        def format_docs(docs):
            return "\n\n".join([doc.page_content for doc in docs])
        
        rag_chain = (
            {
                "context": retriever | format_docs,
                "question": RunnablePassthrough()
            }
            | prompt
            | llm
            | StrOutputParser()
        )
        
        return rag_chain
        
    except Exception as e:
        st.error(f"Error creating RAG chain: {str(e)}")
        import traceback
        st.error(f"Traceback: {traceback.format_exc()}")
        return None

def upload_document():
    """Handle document uploads with auto-reindex"""
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown('<h4 style="color: white; margin-bottom: 1rem;">📤 Upload Documents</h4>', unsafe_allow_html=True)
    
    uploaded_files = st.file_uploader(
        "Upload text or PDF files",
        type=['txt', 'pdf'],
        accept_multiple_files=True,
        help="Upload documents to add to the knowledge base"
    )
    
    if uploaded_files:
        APP_CONFIG = read_json(file_path='config.json')
        DATA_PATH = f"{APP_CONFIG.get('imgs_path', './data')}/rag"
        os.makedirs(DATA_PATH, exist_ok=True)
        
        # Show upload summary
        st.write(f"**Ready to upload {len(uploaded_files)} file(s):**")
        for file in uploaded_files:
            st.write(f"- {file.name} ({file.size / 1024:.1f} KB)")
    
    if uploaded_files and st.button("📥 Add to Knowledge Base", use_container_width=True, type="primary"):
        APP_CONFIG = read_json(file_path='config.json')
        DATA_PATH = f"{APP_CONFIG.get('imgs_path', './data')}/rag"
        
        saved_count = 0
        for uploaded_file in uploaded_files:
            try:
                file_path = os.path.join(DATA_PATH, uploaded_file.name)
                
                # Save the file
                with open(file_path, 'wb') as f:
                    f.write(uploaded_file.getvalue())
                
                saved_count += 1
                
            except Exception as e:
                st.error(f"Error saving {uploaded_file.name}: {str(e)}")
        
        if saved_count > 0:
            st.success(f"✅ Saved {saved_count} document(s)")
            
            # Clear cached vectorstore to force rebuild
            if 'vectorstore' in st.session_state:
                del st.session_state.vectorstore
            if 'rag_chain' in st.session_state:
                del st.session_state.rag_chain
            
            # Clear FAISS index
            if clear_faiss_index():
                st.info("🗑️ Old FAISS index removed")
            
            # Force page refresh to rebuild index
            st.rerun()
    
    st.markdown('</div>', unsafe_allow_html=True)

def debug_retrieval(query, vectorstore, k_max=3):
    """Debug function to see what documents are being retrieved"""
    if not vectorstore:
        return []
    
    # Debug: Check vectorstore type
    if isinstance(vectorstore, dict):
        st.error("❌ Vectorstore is a dictionary in debug_retrieval!")
        return []
    
    try:
        # Get similar documents
        docs = vectorstore.similarity_search(query, k=k_max)
        return docs
    except Exception as e:
        st.error(f"Debug retrieval error: {str(e)}")
        import traceback
        st.error(f"Traceback: {traceback.format_exc()}")
        return []

def query_documents_directly(query, vectorstore, k=5):
    """Query documents directly without RAG chain"""
    if not vectorstore:
        return "Vectorstore not initialized"
    
    # Debug: Check vectorstore type
    if isinstance(vectorstore, dict):
        return "ERROR: Vectorstore is a dictionary, not a FAISS object!"
    
    try:
        docs = vectorstore.similarity_search(query, k=k)
        
        if not docs:
            return "No documents found matching your query."
        
        result = f"Found {len(docs)} relevant documents:\n\n"
        for i, doc in enumerate(docs):
            filename = doc.metadata.get('filename', 'Unknown')
            source = doc.metadata.get('source', 'Unknown')
            result += f"**Document {i+1}** ({filename}):\n"
            result += f"*Source: {os.path.basename(source)}*\n"
            result += doc.page_content[:300] + ("..." if len(doc.page_content) > 300 else "") + "\n\n"
        
        return result
    except Exception as e:
        return f"Error: {str(e)}"

# Initialize vectorstore and store in session state
if 'vectorstore' not in st.session_state or 'api_creds' not in st.session_state:
    with st.spinner('🚀 Initializing AI chatbot...'):
        vectorstore, api_creds = initialize_faiss_vectorstore()
        if vectorstore:
            st.session_state.vectorstore = vectorstore
            st.session_state.api_creds = api_creds
            
            # Debug: Show what was stored
            with st.expander("🔍 Session State Debug", expanded=False):
                st.write(f"Vectorstore type in session: {type(st.session_state.vectorstore)}")
                if isinstance(st.session_state.vectorstore, dict):
                    st.write(f"Dictionary keys: {list(st.session_state.vectorstore.keys())}")
            
            st.success("✅ Chatbot initialized successfully!")
        else:
            st.error("❌ Failed to initialize chatbot. Please check your configuration.")

# Main content area
col1, col2 = st.columns([2, 1])

with col1:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown('<h3 style="color: white; margin-bottom: 1.5rem;">⚙️ Configure Your Chatbot</h3>', unsafe_allow_html=True)
    
    # Chat prompt configuration
    # st.write("#### 🤖 Chatbot Instructions")
    default_instruction = """Use the following pieces of context to answer the question at the end. 
    If you don't know the answer based on the context, just say that you don't know. 
    Don't try to make up an answer. Keep the answer concise and informative.
    
    Context: {context}
    
    Question: {question}
    
    Answer:"""
    
    template = st.text_area(
        'Customize the chatbot instructions',
        value=default_instruction,
        height=150,
        help="Modify how the chatbot should respond to questions"
    )
    
    # Temperature configuration
    st.write("#### 🌡️ Creativity Level")
    temperature = st.slider(
        "Set temperature (0.0 = precise, 1.0 = creative)",
        min_value=0.0,
        max_value=1.0,
        value=0.3,
        step=0.1
    )
    
    # Document retrieval configuration
    st.write("#### 📚 Document Retrieval")
    k_max = st.slider(
        "Number of documents to retrieve",
        min_value=1,
        max_value=10,
        value=3,  # Smaller default
        step=1
    )
    
    # Create RAG chain if vectorstore is available
    if 'vectorstore' in st.session_state and st.session_state.vectorstore:
        # Check vectorstore type
        if isinstance(st.session_state.vectorstore, dict):
            st.error("❌ Vectorstore in session is a dictionary! Please rebuild the knowledge base.")
        else:
            try:
                rag_chain = get_rag_chain(
                    st.session_state.vectorstore,
                    template,
                    temperature,
                    k_max,
                    st.session_state.api_creds
                )
                
                if rag_chain:
                    st.session_state.rag_chain = rag_chain
                    st.success("✅ Chatbot configured successfully!")
                else:
                    st.error("❌ Failed to create RAG chain")
            except Exception as e:
                st.error(f"Error configuring chatbot: {str(e)}")
    else:
        st.warning("⚠️ Please wait for chatbot initialization to complete...")
    
    st.markdown('</div>', unsafe_allow_html=True)

with col2:
    # Document upload section
    upload_document()
    
    # Information section
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown('<h4 style="color: white; margin-bottom: 1rem;">📊 System Status</h4>', unsafe_allow_html=True)
    
    if 'vectorstore' in st.session_state and st.session_state.vectorstore:
        try:
            # Get document info
            APP_CONFIG = read_json(file_path='config.json')
            DATA_PATH = f"{APP_CONFIG.get('imgs_path', './data')}/rag"
            if os.path.exists(DATA_PATH):
                files = [f for f in os.listdir(DATA_PATH) if f.lower().endswith(('.txt', '.pdf'))]
                num_files = len(files)
                
                # Show file list
                with st.expander(f"📁 Documents ({num_files})", expanded=False):
                    for file in files:
                        st.write(f"- {file}")
            else:
                num_files = 0
            
            # Check vectorstore type
            vectorstore = st.session_state.vectorstore
            if isinstance(vectorstore, dict):
                st.error("⚠️ Vectorstore is a dictionary (corrupted)")
                st.metric("Status", "Error")
            else:
                try:
                    # Try to get vector count
                    if hasattr(vectorstore, 'index') and hasattr(vectorstore.index, 'ntotal'):
                        num_vectors = vectorstore.index.ntotal
                    else:
                        num_vectors = "Unknown"
                    
                    col_info1, col_info2 = st.columns(2)
                    with col_info1:
                        st.metric("Vectors", num_vectors)
                        st.metric("Documents", num_files)
                    with col_info2:
                        st.metric("Embeddings", "YandexGPT")
                        st.metric("Retrieval", f"{k_max} docs")
                except:
                    st.info("✅ System Ready")
        except:
            st.info("✅ System Ready")
    else:
        st.warning("System initializing...")
    
    # Debug button
    if st.button("🐛 Debug Vectorstore", use_container_width=True, type="secondary"):
        if 'vectorstore' in st.session_state:
            debug_info = debug_vectorstore(st.session_state.vectorstore)
            st.text_area("Debug Information:", debug_info, height=300)
        else:
            st.warning("No vectorstore in session state")
    
    # Refresh button
    if st.button("🔄 Rebuild Knowledge Base", use_container_width=True, type="secondary"):
        # Clear FAISS index
        clear_faiss_index()
        
        # Clear cached vectorstore
        if 'vectorstore' in st.session_state:
            del st.session_state.vectorstore
        if 'rag_chain' in st.session_state:
            del st.session_state.rag_chain
        
        st.success("Knowledge base cleared. Refreshing...")
        st.rerun()
    
    # Test retrieval button
    if st.button("🔍 Test Document Retrieval", use_container_width=True, type="secondary"):
        if 'vectorstore' in st.session_state:
            test_query = st.text_input("Test query:", "skills", key="test_query")
            if test_query:
                result = query_documents_directly(test_query, st.session_state.vectorstore, k=3)
                st.text_area("Retrieval Results:", result, height=200)
    
    st.markdown('</div>', unsafe_allow_html=True)

# Chat interface
st.markdown('<div class="glass-card">', unsafe_allow_html=True)
st.markdown('<h3 style="color: white; margin-bottom: 1.5rem;">💬 Chat with Your Documents</h3>', unsafe_allow_html=True)

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Hello! I'm your AI assistant. I can help you find information in your documents. Try asking about AI, RAG, or YandexGPT!"}
    ]

# Display chat messages
for message in st.session_state.messages:
    if message["role"] == "assistant":
        with st.chat_message("assistant"):
            st.markdown(f'<div class="chat-message-assistant">{message["content"]}</div>', unsafe_allow_html=True)
    else:
        with st.chat_message("user"):
            st.markdown(f'<div class="chat-message-user">{message["content"]}</div>', unsafe_allow_html=True)

# Chat input
if prompt := st.chat_input("Type your question here..."):
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    # Display user message
    with st.chat_message("user"):
        st.markdown(f'<div class="chat-message-user">{prompt}</div>', unsafe_allow_html=True)
    
    # Generate assistant response
    with st.chat_message("assistant"):
        if 'rag_chain' not in st.session_state:
            st.error("Chatbot is not properly configured. Please check the configuration above.")
        else:
            # Check if vectorstore is valid
            if 'vectorstore' not in st.session_state or not st.session_state.vectorstore:
                st.error("Vectorstore not available. Please rebuild the knowledge base.")
            elif isinstance(st.session_state.vectorstore, dict):
                st.error("Vectorstore is corrupted (dictionary). Please click 'Rebuild Knowledge Base'.")
            else:
                try:
                    # Show debug information in expander
                    with st.expander("🔍 Debug: Retrieved Documents", expanded=False):
                        if 'vectorstore' in st.session_state:
                            debug_docs = debug_retrieval(prompt, st.session_state.vectorstore, k_max)
                            if debug_docs:
                                for i, doc in enumerate(debug_docs):
                                    st.write(f"**Document {i+1}:**")
                                    st.text(doc.page_content[:500] + "..." if len(doc.page_content) > 500 else doc.page_content)
                                    st.write(f"Source: {os.path.basename(doc.metadata.get('source', 'Unknown'))}")
                                    st.divider()
                            else:
                                st.write("No documents retrieved.")
                    
                    with st.spinner("🔍 Searching documents..."):
                        response = st.session_state.rag_chain.invoke(prompt)
                    
                    # Display assistant response
                    st.markdown(f'<div class="chat-message-assistant">{response}</div>', unsafe_allow_html=True)
                    
                    # Add assistant response to chat history
                    st.session_state.messages.append({"role": "assistant", "content": response})
                    
                except Exception as e:
                    error_msg = f"Sorry, I encountered an error: {str(e)}"
                    st.markdown(f'<div class="chat-message-assistant">{error_msg}</div>', unsafe_allow_html=True)
                    st.session_state.messages.append({"role": "assistant", "content": error_msg})

# Chat controls
col_btn1, col_btn2 = st.columns(2)
with col_btn1:
    if st.button("🗑️ Clear Chat History", use_container_width=True, type="secondary"):
        st.session_state.messages = [
            {"role": "assistant", "content": "Chat history cleared. How can I help you?"}
        ]
        st.rerun()

with col_btn2:
    if st.button("📝 View Documents", use_container_width=True, type="secondary"):
        APP_CONFIG = read_json(file_path='config.json')
        DATA_PATH = f"{APP_CONFIG.get('imgs_path', './data')}/rag"
        if os.path.exists(DATA_PATH):
            files = [f for f in os.listdir(DATA_PATH) if f.lower().endswith(('.txt', '.pdf'))]
            if files:
                st.info(f"📁 Documents in knowledge base: {', '.join(files)}")
            else:
                st.warning("No documents found in knowledge base")
        else:
            st.warning("Knowledge base directory does not exist")

st.markdown('</div>', unsafe_allow_html=True)

# Footer
st.markdown("""
<div style="text-align: center; padding: 2rem; color: rgba(255,255,255,0.6); font-size: 0.9rem;">
    <p>VectorText.AI RAG Chatbot | Powered by LangChain & YandexGPT</p>
    <p>For educational purposes | DL Course M2</p>
</div>
""", unsafe_allow_html=True)
import os
from dotenv import load_dotenv
import sqlite3
import uuid
import trafilatura
import requests
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_experimental.text_splitter import SemanticChunker
from pypdf import PdfReader
from io import BytesIO
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_experimental.graph_transformers import LLMGraphTransformer
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
import json
import numpy as np
import faiss
import pickle
import google.generativeai as genai

# Load environment variables
load_dotenv()

# Configuration
CHROMA_PATH = "./chroma_db"
KG_DB_PATH = "./knowledge_graph.db"
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

# Validate API key
if not GOOGLE_API_KEY:
    raise ValueError("GOOGLE_API_KEY not found in environment variables. Please check your .env file.")
print(f"✓ Google API Key loaded: {GOOGLE_API_KEY[:10]}...", flush=True)

# Initialize SQLite for Knowledge Graph
def init_kg_database():
    """Initialize SQLite database for knowledge graph storage"""
    conn = sqlite3.connect(KG_DB_PATH)
    cursor = conn.cursor()
    
    # Create entities table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS entities (
            id TEXT PRIMARY KEY,
            session_id TEXT NOT NULL,
            entity_name TEXT NOT NULL,
            entity_type TEXT NOT NULL,
            properties TEXT,
            source_url TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    # Create relationships table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS relationships (
            id TEXT PRIMARY KEY,
            session_id TEXT NOT NULL,
            source_entity TEXT NOT NULL,
            target_entity TEXT NOT NULL,
            relationship_type TEXT NOT NULL,
            properties TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    # Create indexes for faster queries
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_session_entities ON entities(session_id)')
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_session_relationships ON relationships(session_id)')
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_entity_name ON entities(entity_name)')
    
    conn.commit()
    conn.close()

# Initialize database
init_kg_database()

# Configure Google Generative AI for embeddings
genai.configure(api_key=GOOGLE_API_KEY)
print(f"✓ Google API Key loaded: {GOOGLE_API_KEY[:10]}...", flush=True)

# FAISS Vector Store Configuration
FAISS_INDEX_PATH = "./faiss_index.pkl"
FAISS_METADATA_PATH = "./faiss_metadata.pkl"
EMBEDDING_DIMENSION = 768  # Google embeddings dimension

def generate_embeddings(texts: list[str]) -> np.ndarray:
    """Generate embeddings using Google's Generative AI"""
    import time
    embeddings = []
    
    for idx, text in enumerate(texts):
        retry_count = 0
        max_retries = 3
        
        while retry_count < max_retries:
            try:
                # Truncate text if too long
                if len(text) > 8000:
                    text = text[:8000]
                
                result = genai.embed_content(
                    model="models/embedding-001",
                    content=text,
                    task_type="retrieval_document"
                )
                embeddings.append(result['embedding'])
                break
                
            except Exception as e:
                retry_count += 1
                if retry_count < max_retries:
                    time.sleep(retry_count * 2)
                else:
                    print(f"❌ Embedding failed for text {idx+1}: {e}", flush=True)
                    embeddings.append([0.0] * EMBEDDING_DIMENSION)
    
    return np.array(embeddings, dtype='float32')

def load_faiss_index():
    """Load FAISS index and metadata from disk"""
    if os.path.exists(FAISS_INDEX_PATH) and os.path.exists(FAISS_METADATA_PATH):
        with open(FAISS_INDEX_PATH, 'rb') as f:
            index = pickle.load(f)
        with open(FAISS_METADATA_PATH, 'rb') as f:
            metadata = pickle.load(f)
        print(f"✓ Loaded FAISS index with {index.ntotal} vectors", flush=True)
        return index, metadata
    else:
        # Create new index
        index = faiss.IndexFlatL2(EMBEDDING_DIMENSION)
        metadata = {"documents": [], "session_ids": [], "sources": []}
        print("✓ Created new FAISS index", flush=True)
        return index, metadata

def save_faiss_index(index, metadata):
    """Save FAISS index and metadata to disk"""
    with open(FAISS_INDEX_PATH, 'wb') as f:
        pickle.dump(index, f)
    with open(FAISS_METADATA_PATH, 'wb') as f:
        pickle.dump(metadata, f)
    print(f"✓ Saved FAISS index with {index.ntotal} vectors", flush=True)

# Initialize FAISS
faiss_index, faiss_metadata = load_faiss_index()

# Initialize LangChain components
embeddings = GoogleGenerativeAIEmbeddings(
    model="models/embedding-001",
    google_api_key=GOOGLE_API_KEY
)
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash-lite",
    google_api_key=GOOGLE_API_KEY,
    temperature=0
)

def extract_content_from_url(url: str) -> str:
    """
    Extracts clean text content from a URL using trafilatura with fallback methods.
    Handles PDFs, HTML pages, and other document types.
    """
    try:
        # Check if URL is a PDF
        if url.lower().endswith('.pdf'):
            print(f"  → Detected PDF file, downloading...")
            response = requests.get(url, timeout=60, headers={
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
            })
            
            if response.status_code == 200:
                pdf_file = BytesIO(response.content)
                reader = PdfReader(pdf_file)
                text = ""
                for page in reader.pages:
                    text += page.extract_text() + "\n"
                print(f"  → Extracted {len(text)} chars from PDF")
                return text
        
        # Try trafilatura first (best for articles)
        downloaded = trafilatura.fetch_url(url)
        if downloaded:
            # Use more aggressive extraction settings
            text = trafilatura.extract(
                downloaded, 
                include_comments=False, 
                include_tables=True,
                include_links=False,
                no_fallback=False,  # Enable fallback extraction
                favor_recall=True    # Get more content even if less precise
            )
            if text and len(text) > 100:
                return text
        
        # Fallback: Try with BeautifulSoup for difficult pages
        from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning
        import warnings
        warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)
        
        response = requests.get(url, timeout=30, headers={
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        })
        
        if response.status_code == 200:
            soup = BeautifulSoup(response.content, 'lxml')
            
            # Remove script and style elements
            for script in soup(["script", "style", "nav", "footer", "header"]):
                script.decompose()
            
            # Get text
            text = soup.get_text(separator=' ', strip=True)
            
            # Clean up whitespace
            lines = (line.strip() for line in text.splitlines())
            chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
            text = ' '.join(chunk for chunk in chunks if chunk)
            
            return text if len(text) > 100 else ""
        
        return ""
        
    except Exception as e:
        print(f"Error extracting from {url}: {e}")
        return ""

def semantic_chunking_langchain(text: str, source_url: str) -> list[Document]:
    """
    Uses LangChain's SemanticChunker with embeddings for intelligent chunking.
    Falls back to RecursiveCharacterTextSplitter if semantic chunking fails.
    """
    try:
        # Try semantic chunking first
        semantic_chunker = SemanticChunker(
            embeddings=embeddings,
            breakpoint_threshold_type="percentile",
            breakpoint_threshold_amount=75
        )
        chunks = semantic_chunker.create_documents([text])
        
        # Add metadata to chunks
        for chunk in chunks:
            chunk.metadata = {"source": source_url}
        
        return chunks
    except Exception as e:
        print(f"Semantic chunking failed, using recursive splitter: {e}")
        # Fallback to recursive character text splitter
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
        chunks = text_splitter.create_documents([text], metadatas=[{"source": source_url}])
        return chunks

def extract_knowledge_graph(chunks: list[Document], session_id: str):
    """
    Extracts M&A-focused knowledge graph with sophisticated entity extraction.
    Uses custom prompts to identify financial, legal, and market entities critical for M&A analysis.
    Stores in SQLite database.
    """
    conn = sqlite3.connect(KG_DB_PATH)
    cursor = conn.cursor()
    
    try:
        # Use LangChain's graph transformer with M&A-focused configuration
        # The allowed_nodes and allowed_relationships guide the extraction
        graph_transformer = LLMGraphTransformer(
            llm=llm,
            allowed_nodes=[
                "COMPANY", "PERSON", "FINANCIAL_METRIC", "LEGAL_ENTITY", 
                "MARKET", "RISK", "ASSET", "SYNERGY", "TIMELINE", "VALUATION_METHOD"
            ],
            allowed_relationships=[
                "ACQUIRES", "MERGES_WITH", "INVESTS_IN", "REPORTS_TO", "ADVISES", 
                "OWNS", "GENERATES_REVENUE", "HAS_DEBT", "VALUES_AT", "COMPETES_WITH",
                "OPERATES_IN", "TARGETS_MARKET", "IDENTIFIES_RISK", "MITIGATES",
                "REQUIRES_APPROVAL", "CREATES_SYNERGY", "LEVERAGES", "DEPENDS_ON"
            ],
            node_properties=["description", "value", "date", "amount"],
            relationship_properties=["description", "value", "confidence"]
        )
        
        # Process chunks in smaller batches
        batch_size = 3
        total_nodes = 0
        total_relationships = 0
        
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i + batch_size]
            
            try:
                # Extract graph from batch
                graph_documents = graph_transformer.convert_to_graph_documents(batch)
                
                # Store each graph element in SQLite
                for graph_doc in graph_documents:
                    source_url = graph_doc.source.metadata.get("source", "unknown")
                    
                    # Store entities
                    for node in graph_doc.nodes:
                        entity_id = str(uuid.uuid4())
                        properties = json.dumps(node.properties if hasattr(node, 'properties') else {})
                        
                        cursor.execute('''
                            INSERT INTO entities (id, session_id, entity_name, entity_type, properties, source_url)
                            VALUES (?, ?, ?, ?, ?, ?)
                        ''', (entity_id, session_id, node.id, node.type, properties, source_url))
                        
                        total_nodes += 1
                    
                    # Store relationships
                    for relationship in graph_doc.relationships:
                        rel_id = str(uuid.uuid4())
                        properties = json.dumps(relationship.properties if hasattr(relationship, 'properties') else {})
                        
                        cursor.execute('''
                            INSERT INTO relationships (id, session_id, source_entity, target_entity, relationship_type, properties)
                            VALUES (?, ?, ?, ?, ?, ?)
                        ''', (rel_id, session_id, relationship.source.id, relationship.target.id, 
                              relationship.type, properties))
                        
                        total_relationships += 1
                
                conn.commit()
                        
            except Exception as e:
                print(f"Error processing batch {i//batch_size + 1}: {e}")
                continue
        
        conn.close()
        return {"nodes": total_nodes, "relationships": total_relationships}
        
    except Exception as e:
        print(f"Knowledge graph extraction failed: {e}")
        conn.close()
        return {"nodes": 0, "relationships": 0}

def process_urls(urls: list[str], session_id: str, max_docs: int = 50):
    """
    Main pipeline: extracts content from URLs, chunks semantically, 
    builds knowledge graph, and indexes to ChromaDB.
    Automatically cleans up on error.
    """
    all_chunks = []
    processed_urls = 0
    
    # Limit to max_docs URLs
    urls_to_process = urls[:max_docs]
    
    try:
        for idx, url in enumerate(urls_to_process):
            print(f"Processing {idx + 1}/{len(urls_to_process)}: {url}", flush=True)
            
            # 1. Extract content from URL
            raw_text = extract_content_from_url(url)
            
            if not raw_text or len(raw_text) < 50:  # Lowered threshold
                print(f"Skipping {url} - insufficient content (extracted {len(raw_text)} chars)", flush=True)
                continue
            
            print(f"  → Extracted {len(raw_text)} characters from {url}", flush=True)
            
            # 2. Semantic chunking
            chunks = semantic_chunking_langchain(raw_text, url)
            all_chunks.extend(chunks)
            processed_urls += 1
            
            print(f"  → Created {len(chunks)} chunks from {url}")
        
        if not all_chunks:
            return {"status": "error", "message": "No content extracted from URLs"}
        
        # 3. Index to ChromaDB first (more critical)
        print("Indexing to ChromaDB...", flush=True)
        
        try:
            print(f"  → Preparing {len(all_chunks)} chunks for indexing...", flush=True)
            
            # Filter out empty chunks
            valid_chunks = []
            valid_texts = []
            valid_ids = []
            valid_metadatas = []
            
            import time
            timestamp = int(time.time() * 1000)
            
            for i, chunk in enumerate(all_chunks):
                text = chunk.page_content.strip()
                if text and len(text) > 10:  # Must have at least 10 characters
                    valid_chunks.append(chunk)
                    valid_texts.append(text)
                    valid_ids.append(f"{session_id}_{timestamp}_{i}")
                    valid_metadatas.append({
                        "session_id": session_id,
                        "source": chunk.metadata.get("source", "unknown")
                    })
            
            print(f"  → Filtered to {len(valid_texts)} valid chunks (from {len(all_chunks)} total)", flush=True)
            
            if not valid_texts:
                print("⚠️ No valid chunks to index!", flush=True)
                return {"status": "error", "message": "No valid content to index"}
            
            print(f"  → Generating embeddings for {len(valid_texts)} chunks...", flush=True)
            
            # Generate embeddings for all texts
            embeddings_array = generate_embeddings(valid_texts)
            
            print(f"  → Adding {len(valid_texts)} vectors to FAISS index...", flush=True)
            
            # Add to FAISS index
            faiss_index.add(embeddings_array)
            
            # Store metadata
            faiss_metadata["documents"].extend(valid_texts)
            faiss_metadata["session_ids"].extend([session_id] * len(valid_texts))
            faiss_metadata["sources"].extend([meta["source"] for meta in valid_metadatas])
            
            # Save index to disk
            save_faiss_index(faiss_index, faiss_metadata)
            
            all_chunks = valid_chunks
            print(f"✓ Successfully indexed {len(valid_texts)} chunks to FAISS", flush=True)
        except Exception as chroma_error:
            print(f"❌ ChromaDB indexing failed: {chroma_error}", flush=True)
            import traceback
            traceback.print_exc()
            raise chroma_error
        
        # 4. Build Knowledge Graph (optional, continues even if it fails)
        kg_stats = {"nodes": 0, "relationships": 0}
        try:
            print("Building knowledge graph...")
            kg_stats = extract_knowledge_graph(all_chunks, session_id)
            print(f"✓ Built KG with {kg_stats['nodes']} nodes and {kg_stats['relationships']} relationships")
        except Exception as kg_error:
            print(f"⚠️ Knowledge graph extraction failed (non-critical): {kg_error}")
            import traceback
            traceback.print_exc()
        
        return {
            "status": "success",
            "urls_processed": processed_urls,
            "total_chunks": len(all_chunks),
            "kg_nodes": kg_stats["nodes"],
            "kg_relationships": kg_stats["relationships"]
        }
    
    except Exception as e:
        # Auto-cleanup on error
        print(f"Error during processing, cleaning up session {session_id}...")
        print(f"Exception details: {type(e).__name__}: {str(e)}")
        import traceback
        traceback.print_exc()
        
        try:
            clear_session_data(session_id)
        except Exception as cleanup_error:
            print(f"Cleanup also failed: {cleanup_error}")
        
        raise e

def clear_session_data(session_id: str):
    """
    Clears all data for a specific session from FAISS and SQLite KG database.
    """
    global faiss_index, faiss_metadata
    faiss_deleted = 0
    kg_deleted = 0
    
    try:
        # Clear FAISS - remove vectors with this session_id
        try:
            # Find indices to keep (all except this session)
            indices_to_keep = [i for i, sid in enumerate(faiss_metadata["session_ids"]) if sid != session_id]
            indices_to_delete = [i for i, sid in enumerate(faiss_metadata["session_ids"]) if sid == session_id]
            faiss_deleted = len(indices_to_delete)
            
            if indices_to_keep:
                # Rebuild index with remaining vectors
                new_index = faiss.IndexFlatL2(EMBEDDING_DIMENSION)
                kept_embeddings = []
                
                # Extract embeddings for vectors to keep
                for i in indices_to_keep:
                    vec = faiss_index.reconstruct(int(i))
                    kept_embeddings.append(vec)
                
                if kept_embeddings:
                    new_index.add(np.array(kept_embeddings, dtype='float32'))
                
                # Update metadata
                faiss_metadata = {
                    "documents": [faiss_metadata["documents"][i] for i in indices_to_keep],
                    "session_ids": [faiss_metadata["session_ids"][i] for i in indices_to_keep],
                    "sources": [faiss_metadata["sources"][i] for i in indices_to_keep]
                }
                faiss_index = new_index
                save_faiss_index(faiss_index, faiss_metadata)
            else:
                # All data belongs to this session, clear everything
                faiss_index = faiss.IndexFlatL2(EMBEDDING_DIMENSION)
                faiss_metadata = {"documents": [], "session_ids": [], "sources": []}
                save_faiss_index(faiss_index, faiss_metadata)
            
            print(f"Deleted {faiss_deleted} chunks from FAISS for session {session_id}")
        except Exception as e:
            print(f"FAISS clear warning: {e}")
        
        # Clear SQLite KG database
        try:
            conn = sqlite3.connect(KG_DB_PATH)
            cursor = conn.cursor()
            
            cursor.execute('DELETE FROM entities WHERE session_id = ?', (session_id,))
            entities_deleted = cursor.rowcount
            
            cursor.execute('DELETE FROM relationships WHERE session_id = ?', (session_id,))
            rels_deleted = cursor.rowcount
            
            kg_deleted = entities_deleted + rels_deleted
            conn.commit()
            conn.close()
            
            print(f"Deleted {kg_deleted} knowledge graph entries from SQLite for session {session_id}")
        except Exception as e:
            print(f"SQLite clear warning: {e}")
        
        return {
            "status": "success",
            "chroma_deleted": faiss_deleted,
            "firestore_deleted": kg_deleted
        }
    except Exception as e:
        print(f"Error clearing session data: {e}")
        return {"status": "error", "message": str(e)}

def clear_all_data():
    """
    Clears ALL data from FAISS and SQLite KG database (use with caution).
    """
    global faiss_index, faiss_metadata
    
    try:
        # Clear all from FAISS
        try:
            faiss_index = faiss.IndexFlatL2(EMBEDDING_DIMENSION)
            faiss_metadata = {"documents": [], "session_ids": [], "sources": []}
            save_faiss_index(faiss_index, faiss_metadata)
            print("Cleared all FAISS data")
        except Exception as e:
            print(f"FAISS clear error: {e}")
        
        # Clear all from SQLite KG database
        try:
            conn = sqlite3.connect(KG_DB_PATH)
            cursor = conn.cursor()
            
            cursor.execute('DELETE FROM entities')
            entities_deleted = cursor.rowcount
            
            cursor.execute('DELETE FROM relationships')
            rels_deleted = cursor.rowcount
            
            total_deleted = entities_deleted + rels_deleted
            conn.commit()
            conn.close()
            
            print(f"Deleted {total_deleted} entries from SQLite KG database")
        except Exception as e:
            print(f"SQLite clear error: {e}")
            total_deleted = 0
        
        return {
            "status": "success",
            "message": f"Cleared all data. Deleted {total_deleted} KG entries."
        }
    except Exception as e:
        print(f"Error clearing all data: {e}")
        return {"status": "error", "message": str(e)}
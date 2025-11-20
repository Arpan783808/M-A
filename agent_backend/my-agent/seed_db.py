import os
import chromadb
from chromadb.utils import embedding_functions
from dotenv import load_dotenv

load_dotenv()

# --- Configuration ---
# Must match the path used in your Agent code
DB_PATH = "./chroma_db"
COLLECTION_NAME = "deal_documents"

# check api key
if not os.getenv("GOOGLE_API_KEY"):
    raise ValueError("❌ GOOGLE_API_KEY not found. Check your .env file.")

print(f"🚀 Initializing ChromaDB at {DB_PATH}...")

# 1. Setup Embedding Function (MUST match Agent's)
local_ef = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)
# 2. Connect to Persistent Client
client = chromadb.PersistentClient(path=DB_PATH)

# 3. Reset/Create Collection
# We delete it first to ensure a clean slate for testing
try:
    client.delete_collection(COLLECTION_NAME)
    print("   Existing collection deleted.")
except:
    pass

collection = client.create_collection(
    name=COLLECTION_NAME, embedding_function=local_ef
)

# --- 4. The Mock Data (The "Chunks") ---
# We create data for TWO different deals to test the "Session ID" security.

documents = [
    # === SESSION 1: The "Acme Corp" Deal (Risky) ===
    # Legal Chunks
    "The Company is currently a defendant in a class-action lawsuit filed by 5,000 employees regarding unpaid overtime.",
    "CHANGE OF CONTROL: Upon the acquisition of more than 50% of voting stock, all unvested executive stock options shall immediately accelerate.",
    "The Intellectual Property 'Project X' is currently under dispute with a former contractor who claims ownership.",
    # Finance Chunks
    "FY2024 Revenue was $50M, a decrease of 10% Year-over-Year.",
    "The company holds $25M in short-term debt obligations due within 6 months.",
    "EBITDA margins have compressed to 5% due to rising supplier costs.",
    # === SESSION 2: The "Globex" Deal (Healthy - Distractor Data) ===
    "Globex Corp has zero pending litigation.",
    "Revenue grew by 40% last year reaching $100M.",
    "The founder retains full control; no change of control clauses exist.",
]

metadatas = [
    # Metadata tags connect chunks to a specific session
    {"session_id": "session_acme_001", "type": "legal"},
    {"session_id": "session_acme_001", "type": "legal"},
    {"session_id": "session_acme_001", "type": "legal"},
    {"session_id": "session_acme_001", "type": "finance"},
    {"session_id": "session_acme_001", "type": "finance"},
    {"session_id": "session_acme_001", "type": "finance"},
    # Distractor data for Session 2
    {"session_id": "session_globex_999", "type": "general"},
    {"session_id": "session_globex_999", "type": "general"},
    {"session_id": "session_globex_999", "type": "general"},
]

ids = [
    "acme_legal_01",
    "acme_legal_02",
    "acme_legal_03",
    "acme_fin_01",
    "acme_fin_02",
    "acme_fin_03",
    "globex_01",
    "globex_02",
    "globex_03",
]

# 5. Ingest Data
print("📥 Ingesting chunks...")
collection.add(documents=documents, metadatas=metadatas, ids=ids)

print(f"✅ Success! Stored {collection.count()} chunks in '{COLLECTION_NAME}'.")
print("   - Session 'session_acme_001': 6 chunks")
print("   - Session 'session_globex_999': 3 chunks")

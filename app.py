import streamlit as st

# --- Config & Style FIRST ---
st.set_page_config(page_title="M&A Analyst Expert", layout="wide", page_icon="💼")

import warnings
import os

# Suppress warnings
warnings.filterwarnings('ignore', category=UserWarning, module='google.auth._default')
warnings.filterwarnings('ignore', category=RuntimeWarning)
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # Suppress TensorFlow warnings

import uuid
import asyncio
import traceback
from data_pipeline import process_urls, clear_session_data
from agent import run_analysis_pipeline, run_chat_response, ensure_session
from google.adk.memory import InMemoryMemoryService
from google.adk.sessions import InMemorySessionService
# Custom CSS for "Professional/Subtle" look
st.markdown("""
    <style>
    .stApp { background-color: #f8f9fa; }
    .main-header { color: #2c3e50; font-family: 'Helvetica Neue', sans-serif; }
    .report-box { background-color: white; padding: 20px; border-radius: 10px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }
    div[data-testid="stTabs"] > div[role="tablist"] {
        position: sticky;
        top: 70px;
        z-index: 5;
        background-color: #f8f9fa;
        padding-bottom: 0.5rem;
    }
    </style>
""", unsafe_allow_html=True)

# --- Services Initialization ---
# Use st.cache_resource to create singleton instances of the services.
# This ensures that the same instances are used across reruns.
@st.cache_resource
def get_memory_service():
    return InMemoryMemoryService()

@st.cache_resource
def get_session_service():
    return InMemorySessionService()

memory_service = get_memory_service()
session_service = get_session_service()


# --- Session State ---
if "session_id" not in st.session_state:
    st.session_state["session_id"] = f"deal_{str(uuid.uuid4())[:8]}"
if "chat_history" not in st.session_state:
    st.session_state["chat_history"] = []
if "analysis_report" not in st.session_state:
    st.session_state["analysis_report"] = None
    
def ensure_streamlit_session(session_id: str):
    session = st.session_state.get("adk_session")
    if session and getattr(session, "id", None) == session_id:
        return session

    session = asyncio.run(ensure_session(session_service, session_id))
    st.session_state["adk_session"] = session
    return session


# --- Main Header ---
st.markdown("<h1 class='main-header'>M&A Analyst Expert 💼</h1>", unsafe_allow_html=True)

# --- Sidebar: Document Intake ---
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/2706/2706950.png", width=50)
    st.title("Deal Room")
    st.markdown(f"**Session ID:** `{st.session_state['session_id']}`")

    col1, col2 = st.columns(2)
    with col1:
        if st.button("🔄 New Session", use_container_width=True):
            try:
                clear_session_data(st.session_state["session_id"])
            except Exception as e:
                print(f"Note: {e}")

            st.session_state["session_id"] = f"deal_{str(uuid.uuid4())[:8]}"
            st.session_state["chat_history"] = []
            st.session_state["analysis_report"] = None
            st.session_state.pop("adk_session", None)

            st.success("✅ New session created!")
            st.rerun()

    with col2:
        if st.button("🧹 Clear This Session", use_container_width=True):
            with st.spinner("Clearing session data..."):
                try:
                    result = clear_session_data(st.session_state["session_id"])
                    st.success(
                        f"✅ Cleared {result.get('chroma_deleted', 0)} chunks and "
                        f"{result.get('firestore_deleted', 0)} knowledge graph entries"
                    )
                    st.session_state["chat_history"] = []
                    st.session_state["analysis_report"] = None
                    st.session_state.pop("adk_session", None)
                except Exception as e:
                    st.error(f"Error: {e}")

    st.divider()
    st.markdown("### 📄 Add Deal Documents")
    urls_input = st.text_area(
        "Enter URLs (one per line, up to 50 documents)",
        placeholder="https://example.com/article1\nhttps://example.com/article2\n...",
        height=150
    )

    if st.button("🔍 Process & Index URLs", use_container_width=True):
        if urls_input.strip():
            urls_list = [url.strip() for url in urls_input.split('\n') if url.strip()]

            with st.spinner(f"Processing {len(urls_list)} URLs & Building Knowledge Graph..."):
                try:
                    result = process_urls(urls_list, st.session_state["session_id"], max_docs=50)

                    if result.get("status") == "success":
                        st.success(f"✅ Processed {result.get('urls_processed', 0)} URLs!")
                        st.info(
                            f"📊 Chunks: {result.get('total_chunks', 0)} | "
                            f"Entities: {result.get('kg_nodes', 0)} | "
                            f"Relationships: {result.get('kg_relationships', 0)}"
                        )
                    else:
                        st.error(f"Processing failed: {result.get('message', 'Unknown error')}")
                        st.warning("Cleaning up failed session data...")
                        clear_session_data(st.session_state["session_id"])

                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")
                    st.warning("🧹 Auto-cleanup: Session data cleared due to error")
                    with st.expander("Show error details"):
                        st.text(traceback.format_exc())
        else:
            st.warning("Please enter at least one URL")

    st.divider()

    if st.button("🚀 Run M&A Swarm Analysis", use_container_width=True):
        with st.spinner("Agents are analyzing Legal, Finance & Market data..."):
            try:
                ensure_streamlit_session(st.session_state["session_id"])

                result = asyncio.run(
                    run_analysis_pipeline(
                        st.session_state["session_id"],
                        session_service,
                        memory_service,
                    )
                )
                st.session_state["analysis_report"] = result
                st.rerun()
            except Exception as e:
                st.error(f"❌ Analysis failed: {str(e)}")
                with st.expander("Show error details"):
                    st.text(traceback.format_exc())

# --- Main Area: Tabs ---
tabs = st.tabs(["� Analysis Report", "�💬 Chat"])

with tabs[0]:
    st.markdown("### M&A Swarm Analysis Report")
    if st.session_state.get("analysis_report"):
        st.markdown(st.session_state["analysis_report"])
    else:
        st.info("Run the M&A Swarm Analysis from the sidebar to generate a report.")

with tabs[1]:
    st.markdown("### Chat with your M&A Analyst")

    chat_area = st.container()
    with chat_area:
        if st.session_state.chat_history:
            for message in st.session_state.chat_history:
                with st.chat_message(message["role"]):
                    st.markdown(message["content"])
        else:
            st.info("Ask a question to begin the conversation.")

    prompt = st.chat_input("Ask a follow-up question...")
    if prompt:
        st.session_state.chat_history.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.spinner("Thinking..."):
            try:
                ensure_streamlit_session(st.session_state["session_id"])

                response = asyncio.run(
                    run_chat_response(
                        prompt,
                        st.session_state["session_id"],
                        session_service,
                        memory_service,
                    )
                )
                st.session_state.chat_history.append(
                    {"role": "assistant", "content": response}
                )
                st.rerun()
            except Exception as e:
                st.error(f"❌ Chat failed: {str(e)}")
                with st.expander("Show error details"):
                    st.text(traceback.format_exc())
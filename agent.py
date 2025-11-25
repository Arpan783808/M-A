import asyncio
import os
from dotenv import load_dotenv
from google.adk.agents import Agent, ParallelAgent, SequentialAgent
from google.adk.models.google_llm import Gemini
from google.adk.runners import Runner
from google.adk.memory import InMemoryMemoryService
from google.adk.sessions import InMemorySessionService, Session
from google.adk.tools import FunctionTool, google_search
from google.genai import types
from google.genai.types import Content, Part
import sqlite3
import json
from data_pipeline import faiss_index, faiss_metadata, generate_embeddings
import numpy as np
# Load environment variables
load_dotenv()

# --- Constants ---
APP_NAME = "MergerAnalyst"
MODEL_NAME = "gemini-2.5-flash-lite"
DB_URL = "sqlite+aiosqlite:///./deal_history.db"
KG_DB_PATH = "./knowledge_graph.db"
USER_ID = "user"

# Cache of active ADK session objects keyed by session name
SESSIONS: dict[str, Session] = {}


async def ensure_session(
    session_service: InMemorySessionService,
    session_name: str,
    user_id: str = USER_ID,
    app_name: str = APP_NAME,
) -> Session:
    """Create or retrieve a session and cache it locally."""
    try:
        session = await session_service.create_session(
            app_name=app_name,
            user_id=user_id,
            session_id=session_name,
        )
    except Exception:
        session = await session_service.get_session(
            app_name=app_name,
            user_id=user_id,
            session_id=session_name,
        )

    SESSIONS[session_name] = session
    return session


async def run_session(
    runner_instance: Runner,
    session_service: InMemorySessionService,
    user_queries: list[str] | str | None = None,
    session_name: str = "default",
    user_id: str = USER_ID,
) -> dict:
    """Utility helper mirroring the ADK notebook pattern."""

    session = await ensure_session(session_service, session_name, user_id=user_id)

    queries: list[str] = []
    if user_queries:
        queries = [user_queries] if isinstance(user_queries, str) else list(user_queries)

    responses: list[str] = []
    for query in queries:
        message = Content(role="user", parts=[Part(text=query)])
        final_response = ""
        async for event in runner_instance.run_async(
            user_id=user_id, session_id=session.id, new_message=message
        ):
            if event.is_final_response():
                text = _extract_event_text(event)
                if text:
                    final_response = text

        if final_response:
            responses.append(final_response)

    return {"session": session, "responses": responses}

def query_chroma_db(query: str, session_id: str) -> str:
    """Searches FAISS Vector DB for document context."""
    try:
        # Generate query embedding
        query_embedding = generate_embeddings([query])[0]
        
        # Search FAISS index
        k = min(5, faiss_index.ntotal)  # Get top 5 or less if fewer vectors exist
        if k == 0:
            return "No documents found."
        
        distances, indices = faiss_index.search(query_embedding.reshape(1, -1), k)
        
        # Filter by session_id and get documents
        results = []
        for idx in indices[0]:
            if idx < len(faiss_metadata["session_ids"]) and faiss_metadata["session_ids"][idx] == session_id:
                results.append(faiss_metadata["documents"][idx])
        
        if not results:
            return "No documents found."
        return "\n".join(results)
    except Exception as e:
        print(f"Error querying FAISS: {e}")
        return "Error searching documents."

def query_knowledge_graph(entity: str, session_id: str) -> str:
    """
    Queries SQLite Knowledge Graph for M&A-relevant entities and relationships.
    Returns structured information about companies, financials, risks, and relationships.
    """
    try:
        conn = sqlite3.connect(KG_DB_PATH)
        cursor = conn.cursor()
        
        # Query for entities matching the search term or showing key M&A data
        if entity.strip():
            # Search for specific entity
            cursor.execute('''
                SELECT entity_name, entity_type, properties, source_url
                FROM entities
                WHERE session_id = ? AND (
                    entity_name LIKE ? OR 
                    entity_type IN ('COMPANY', 'FINANCIAL_METRIC', 'RISK', 'SYNERGY')
                )
                LIMIT 15
            ''', (session_id, f'%{entity}%'))
        else:
            # Get key entities if no specific search
            cursor.execute('''
                SELECT entity_name, entity_type, properties, source_url
                FROM entities
                WHERE session_id = ?
                ORDER BY 
                    CASE entity_type
                        WHEN 'COMPANY' THEN 1
                        WHEN 'FINANCIAL_METRIC' THEN 2
                        WHEN 'RISK' THEN 3
                        ELSE 4
                    END
                LIMIT 20
            ''', (session_id,))
        
        entities = []
        for row in cursor.fetchall():
            entity_name, entity_type, properties, source = row
            entities.append(f"{entity_type}: {entity_name}")
        
        # Query for relationships involving the entity
        if entity.strip():
            cursor.execute('''
                SELECT source_entity, relationship_type, target_entity, properties
                FROM relationships
                WHERE session_id = ? AND (
                    source_entity LIKE ? OR target_entity LIKE ?
                )
                LIMIT 15
            ''', (session_id, f'%{entity}%', f'%{entity}%'))
        else:
            # Get key relationships
            cursor.execute('''
                SELECT source_entity, relationship_type, target_entity, properties
                FROM relationships
                WHERE session_id = ?
                LIMIT 20
            ''', (session_id,))
        
        relationships = []
        for row in cursor.fetchall():
            source, rel_type, target, props = row
            relationships.append(f"{source} --[{rel_type}]--> {target}")
        
        conn.close()
        
        result = []
        if entities:
            result.append(f"Key Entities: {', '.join(entities[:10])}")
        if relationships:
            result.append(f"Relationships: {'; '.join(relationships[:10])}")
        
        return "\n".join(result) if result else f"No knowledge graph data found for '{entity}'"
        
    except Exception as e:
        return f"Error querying knowledge graph: {str(e)}"

chroma_tool = FunctionTool(func=query_chroma_db)
kg_tool = FunctionTool(func=query_knowledge_graph)
search_tool = google_search


def _extract_event_text(event) -> str:
    """Safely pull the first non-empty text part from an ADK event."""
    content = getattr(event, "content", None)
    if not content or not getattr(content, "parts", None):
        return ""

    for part in content.parts:
        text = getattr(part, "text", None)
        if text:
            return text

        # Parts may contain model candidate structures
        candidates = getattr(part, "candidates", None)
        if candidates:
            for candidate in candidates:
                candidate_content = getattr(candidate, "content", None)
                if candidate_content and getattr(candidate_content, "parts", None):
                    for candidate_part in candidate_content.parts:
                        candidate_text = getattr(candidate_part, "text", None)
                        if candidate_text:
                            return candidate_text

    return ""

# --- 1. ANALYSIS AGENTS (The Swarm) ---

legal_agent = Agent(
    name="LegalAgent",
    model=Gemini(model=MODEL_NAME),
    tools=[chroma_tool, kg_tool],
    instruction="Legal Due Diligence Expert. Use query_chroma_db to find contract clauses (change of control, lawsuits). Use query_knowledge_graph to find related entities. Return a risk assessment list.",
    output_key="legal_research"
)

finance_agent = Agent(
    name="FinanceAgent",
    model=Gemini(model=MODEL_NAME),
    tools=[chroma_tool, kg_tool],
    instruction="Financial Analyst. Use query_chroma_db for revenue, debt, EBITDA. Return a financial health summary.",
    output_key="financial_report"
)

market_agent = Agent(
    name="MarketAgent",
    model=Gemini(model=MODEL_NAME),
    tools=[search_tool],
    instruction="Search for external market sentiment and competitor moves.",
    output_key="market_intel"
)

# --- 2. AGGREGATOR (The Sequential Closer) ---
aggregator = Agent(
    name="Aggregator",
    model=Gemini(model=MODEL_NAME),
    instruction="Synthesize the Legal, Financial, and Market reports into a professional M&A Executive Summary. Format nicely with markdown headers.",
    output_key="final_report"
)

# --- 3. CHAT AGENT (The Q&A Bot) ---
chat_agent = Agent(
    name="ChatAssistant",
    model=Gemini(model=MODEL_NAME),
    tools=[chroma_tool],
    instruction="You are a helpful assistant for the M&A Deal. Answer user questions based on context from the query_chroma_db tool and conversation history. Always cite the source if possible."
)

# --- Workflows ---
analysis_workflow = SequentialAgent(
    name="AnalysisFlow",
    sub_agents=[
        ParallelAgent(name="Swarm", sub_agents=[legal_agent, finance_agent, market_agent]),
        aggregator
    ]
)

# Runners are now created inside the functions that use them
async def run_analysis_pipeline(session_id: str, session_service: InMemorySessionService, memory_service: InMemoryMemoryService):
    """Triggers the full analysis swarm."""
    session = await ensure_session(session_service, session_id)

    # Create a runner instance with the provided services
    analysis_runner = Runner(
        agent=analysis_workflow,
        app_name=APP_NAME,
        session_service=session_service,
        memory_service=memory_service
    )
    
    prompt_text = f"Analyze the deal for session {session_id}. Perform full due diligence."
    message = Content(role="user", parts=[Part(text=prompt_text)])
    
    response_text = ""
    async for event in analysis_runner.run_async(user_id=USER_ID, session_id=session.id, new_message=message):
        if event.is_final_response():
            response_text = _extract_event_text(event) or response_text
            
    return response_text

async def run_chat_response(user_query: str, session_id: str, session_service: InMemorySessionService, memory_service: InMemoryMemoryService):
    """Handles Q&A with document context."""
    session = await ensure_session(session_service, session_id)

    # Create a runner instance with the provided services
    chat_runner = Runner(
        agent=chat_agent,
        app_name=APP_NAME,
        session_service=session_service,
        memory_service=memory_service
    )
    
    message = Content(role="user", parts=[Part(text=user_query)])
    
    response_text = ""
    async for event in chat_runner.run_async(user_id=USER_ID, session_id=session.id, new_message=message):
        if event.is_final_response():
            response_text = _extract_event_text(event) or response_text
            
    return response_text
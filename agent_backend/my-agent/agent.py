import asyncio
import os
from dotenv import load_dotenv
from google.adk.agents import Agent, ParallelAgent, SequentialAgent
from google.adk.models.google_llm import Gemini
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.adk.memory import InMemoryMemoryService
from google.adk.tools import FunctionTool
from google.adk.tools.google_search_tool import GoogleSearchTool
from google.genai import errors as genai_errors
from google.genai import types
from google.adk.sessions import DatabaseSessionService
import chromadb
from chromadb.utils import embedding_functions
import logging

load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
APP_NAME = "Merger"
USER_ID = "tester"
DB_URL = "sqlite:///./deal_history.db"
MODEL_NAME = "gemini-2.5-flash-lite"

retry_config = types.HttpRetryOptions(
    attempts=3,
    exp_base=2,
    initial_delay=1,
    http_status_codes=[429, 500, 503, 504],
)

memory_service = InMemoryMemoryService()
session_service = DatabaseSessionService(db_url=DB_URL)


class ResearchWorkflow(SequentialAgent):
    """Local SequentialAgent wrapper to align runner app name inference."""

    pass

chroma_client = chromadb.PersistentClient(path="./chroma_db")

# using google's embedding model
local_ef = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)

collection = chroma_client.get_collection(
    name="deal_documents", embedding_function=local_ef
)

# enable google search usage alongside other tools
market_google_search_tool = GoogleSearchTool(bypass_multi_tools_limit=True)


# 2. Define the Function Tool
def query_chroma_db(query: str, session_id: str) -> str:
    """
    Searches the vector database for legal/financial context specific to the current deal.

    Args:
        query: The specific concept to search for (e.g., "revenue recognition", "lawsuits").
        session_id: The unique ID of the deal/session. This IS MANDATORY to isolate data.

    Returns:
        A string containing the most relevant document excerpts.
    """
    print(f"   [VectorDB] Searching for '{query}' in session '{session_id}'...")

    try:
        results = collection.query(
            query_texts=[query],
            n_results=10,
            where={"session_id": session_id},
        )

        # Handle case where no data is found
        if not results["documents"] or len(results["documents"][0]) == 0:
            return (
                "No relevant documents found in the database for this specific query."
            )

        # Format the output for the LLM
        context_str = f"--- Database Search Results for {session_id} ---\n"
        for i, chunk in enumerate(results["documents"][0]):
            context_str += f"[Result {i+1}]: {chunk}\n"

        return context_str

    except Exception as e:
        return f"Database Error: {str(e)}"


chroma_tool = FunctionTool(func=query_chroma_db)

legal_agent = Agent(
    name="LegalAgent",
    model=Gemini(model=MODEL_NAME, retry_options=retry_config),
    tools=[chroma_tool],
    instruction="""
    You are a Legal Due Diligence expert. 
    Search the internal document (Vector DB) for legal risks.
    Focus on: Lawsuits, IP issues, and Change of Control clauses.
    Return a bulleted list of legal findings.
    use the chroma_tool with session_id and user_query to get context
    """,
    output_key="legal_research",
)

finance_agent = Agent(
    name="FinanceAgent",
    model=Gemini(model=MODEL_NAME, retry_options=retry_config),
    tools=[chroma_tool],
    instruction="""
    You are a Financial Analyst.
    Search the internal document (Vector DB) for financial health indicators.
    Focus on: Revenue, Debt, EBITDA, and Cash Flow.
    Return a summary of the financial state.
    use the chroma_tool with session_id and user_query to get context
    """,
    output_key="financial_report",
)

market_researcher_agent = Agent(
    name="MarketResearcher",
    model=Gemini(model=MODEL_NAME, retry_options=retry_config),
    tools=[market_google_search_tool, chroma_tool],
    instruction="""
    You are a Market Strategist.
    Search the INTERNET for external factors affecting this deal.
    Focus on: Competitor moves, market sentiment, and regulatory news.
    use the chroma_tool with session_id and user_query to get context
    """,
    output_key="market_intel",
)

parallel_research_team = ParallelAgent(
    name="ParallelResearchTeam",
    sub_agents=[legal_agent, finance_agent, market_researcher_agent],
)

aggregator_agent = Agent(
    name="AggregatorAgent",
    model=Gemini(model=MODEL_NAME, retry_options=retry_config),
    instruction="""
    You are the Lead M&A Partner and final responder to the user.

    **Legal Risks (from Internal Docs):**
    {legal_research}
    
    **Financial Health (from Internal Docs):**
    {financial_report}
    
    **Market Landscape (from Public Web):**
    {market_intel}
    
    Task Guidelines:
    1. If the user question is about the M&A deal, synthesize the reports above.
    2. If the user is asking about a previously provided personal fact, use the
       memory context (if present) that accompanies the question and answer directly.
    3. Highlight contradictions (e.g., strong financials but weak market).
    4. Provide a final "Go / No-Go" recommendation when the request is deal related.
    5. For non-deal questions, skip the memo template and respond conversationally.
    """,
    output_key="executive_summary",
)

root_agent = ResearchWorkflow(
    name="ResearchSystem",
    sub_agents=[parallel_research_team, aggregator_agent],
)

print("✅ System Initialized: Parallel Agents (Legal, Finance, Market) -> Aggregator.")

runner = Runner(
    agent=root_agent,
    app_name=APP_NAME,
    session_service=session_service,
    memory_service=memory_service,
)


async def run_session(user_query: str, session_id: str = "session_acme_001"):
    """Runs the agentic workflow."""
    print("hi")
    print(f"\n--- Starting Session: {session_id} ---")
    print(f"User1 > {user_query}\n")

    session = await session_service.get_session(
        app_name=APP_NAME, user_id=USER_ID, session_id=session_id
    )
    print("hi")
    # 2. If not found, create a new one
    if not session:
        print(f"   [Session] ID '{session_id}' not found. Creating new...")
        session = await session_service.create_session(
            app_name=APP_NAME, user_id=USER_ID, session_id=session_id
        )

    # 3. Safety Check: If it's still None, we have a critical DB failure
    if not session:
        return {
            "success": False,
            "response": "Critical Error",
            "message": f"Could not initialize session {session_id}. Check DB connection.",
        }
    augmented_prompt = f"""
    You are analyzing the deal with Session ID: '{session_id}'.
    
    Whenever you use the 'retrieve_deal_context' tool, you MUST pass 
    session_id='{session_id}' as the second argument.
    
    User Query: {user_query}
    """
    query_content = types.Content(
        role="user", parts=[types.Part(text=augmented_prompt)]
    )
    final_answer = None
    print("Analysis > Working...", end="", flush=True)
    try:
        async for event in runner.run_async(
            user_id=USER_ID, session_id=session.id, new_message=query_content
        ):
            if event.is_final_response() and event.content and event.content.parts:
                print(f"\n🤖 Final Report:\n{event.content.parts[0].text}")
                final_answer = event.content.parts[0].text
        if not final_answer:
            return {
                "success": False,
                "response": "Error generating content",
                "message": "no content found",
            }
        return {
            "success": True,
            "response": final_answer,
            "message": "Content Generated Successfully",
        }
    except genai_errors.APIError as err:
        error_msg = f"Gemini API Error: {err.code} - {err.message or 'Unknown'}"
        logging.error(error_msg)
        return {"success": False, "response": None, "message": error_msg}

    except RuntimeError as err:
        error_msg = f"Agent Runtime Error: {str(err)}"
        logging.error(error_msg)
        return {"success": False, "response": None, "message": error_msg}

    except Exception as err:
        error_msg = f"Unexpected System Failure: {str(err)}"
        logging.error(error_msg)
        return {"success": False, "response": None, "message": error_msg}

    finally:
        if session:
            try:
                await memory_service.add_session_to_memory(session)
            except Exception as e:
                print(f"Failed to persist session memory: {e}")


# for testing purposes
async def start_interactive_chat():
    """
    Keeps the script running in a loop so 'InMemory' memory is preserved.
    """
    print("\n--- 🚀 System Online (Type 'exit' to quit) ---")

    # We create the session ONCE at the start
    session_id = "persistent-session-1"
    try:
        session = await session_service.create_session(
            app_name=APP_NAME, user_id=USER_ID, session_id=session_id
        )
    except Exception:
        session = await session_service.get_session(
            app_name=APP_NAME, user_id=USER_ID, session_id=session_id
        )
        if session is None:
            session = await session_service.create_session(
                app_name=APP_NAME, user_id=USER_ID, session_id=session_id
            )

    while True:
        # 1. Get User Input
        user_input = input("\nUser > ")

        if user_input.lower() in ["exit", "quit"]:
            print("Shutting down... Memory will be wiped.")
            break

        query_content = types.Content(role="user", parts=[types.Part(text=user_input)])

        print("Analysis > Working...", end="", flush=True)
        try:
            async for event in runner.run_async(
                user_id=USER_ID, session_id=session.id, new_message=query_content
            ):
                if event.is_final_response() and event.content and event.content.parts:
                    print(f"\r🤖 Agent > {event.content.parts[0].text}")
        except genai_errors.APIError as err:
            print(
                "\r⚠️ Gemini API error: "
                f"{err.code} {err.status or ''} - {err.message or 'Unknown error'}"
            )
        except RuntimeError as err:
            print(f"\r⚠️ Agent runtime error: {err}")
        except Exception as err:  # pylint: disable=broad-except
            print(f"\r⚠️ Unexpected agent failure: {err}")
        finally:
            latest_session = await session_service.get_session(
                app_name=APP_NAME, user_id=USER_ID, session_id=session.id
            )
            if latest_session:
                session = latest_session
                await memory_service.add_session_to_memory(session)


if __name__ == "__main__":
    # asyncio.run(run_session("my name is icarus"))
    asyncio.run(start_interactive_chat())

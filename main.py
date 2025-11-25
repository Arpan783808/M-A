from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List
from data_pipeline import process_urls
from agent import run_analysis_pipeline, run_chat_response

app = FastAPI(title="M&A Analyst API")

@app.get("/")
async def root():
    """Health check endpoint"""
    return {"status": "running", "message": "M&A Analyst API is active"}

class ChatRequest(BaseModel):
    session_id: str
    message: str

class URLProcessRequest(BaseModel):
    session_id: str
    urls: List[str]

@app.post("/api/process-urls")
async def process_url_documents(request: URLProcessRequest):
    """
    Processes multiple URLs: extracts content, chunks semantically,
    builds knowledge graph, and indexes to ChromaDB.
    """
    try:
        if not request.urls:
            raise HTTPException(400, "No URLs provided")
        
        # Limit to 50 URLs as requested
        urls_to_process = request.urls[:50]
        
        result = process_urls(urls_to_process, request.session_id, max_docs=50)
        return result
    except Exception as e:
        raise HTTPException(500, str(e))

@app.post("/api/analyze")
async def analyze_deal(request: ChatRequest):
    """Triggers the multi-agent swarm."""
    result = await run_analysis_pipeline(request.session_id)
    return {"report": result}

@app.post("/api/chat")
async def chat(request: ChatRequest):
    """Chat with the deal docs + memory."""
    response = await run_chat_response(request.message, request.session_id)
    return {"response": response}
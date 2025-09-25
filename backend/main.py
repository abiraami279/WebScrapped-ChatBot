
from fastapi import FastAPI
from pydantic import BaseModel
import os
from sentence_transformers import SentenceTransformer
from openai import OpenAI
from contextlib import asynccontextmanager
from pinecone import Pinecone, ServerlessSpec
from backend.services import crawl_with_hover, chunk_data, embed_and_store_pinecone
import json

app = FastAPI(title="Dotmite Search API")


from dotenv import load_dotenv
load_dotenv()

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
INDEX_NAME = "dotmite"
NAMESPACE = "default"
EMBED_DIM = 384 


model = SentenceTransformer("all-MiniLM-L6-v2")


pc = Pinecone(api_key=PINECONE_API_KEY)


PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")

@asynccontextmanager
async def lifespan(app: FastAPI):
  
    app.state.pc = Pinecone(api_key=PINECONE_API_KEY)
    if INDEX_NAME not in app.state.pc.list_indexes().names():
        print(f"Creating Pinecone index '{INDEX_NAME}'...")
        app.state.pc.create_index(
            name=INDEX_NAME,
            dimension=EMBED_DIM,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1")
        )
    app.state.index = app.state.pc.Index(INDEX_NAME)
    print("Pinecone initialization complete.")
    
    yield 
    
    print("App shutdown. You can clean up resources here if needed.")

app = FastAPI(lifespan=lifespan)


index = pc.Index(INDEX_NAME)

class QueryRequest(BaseModel):
    query: str
    top_k: int = 5

@app.post("/query")
def query_site(request: QueryRequest):
 
    try:
        query_vec = model.encode([request.query])[0].tolist()
    except Exception as e:
        return {"error": f"Failed to generate embedding: {str(e)}"}

    try:
        result = index.query(
            vector=query_vec,
            top_k=request.top_k,
            include_metadata=True,
            namespace=NAMESPACE
        )
    except Exception as e:
        return {"error": f"Pinecone query failed: {str(e)}"}


    relevant_texts = [
        match['metadata']['text']
        for match in result.get('matches', [])
        if match.get('score', 0) < 0.9
    ]

    if not relevant_texts:
        return {"query": request.query, "answer": "No relevant information found."}

    prompt = (
    f"""You are a helpful assistant at dotmite technologies. 
Answer the question using the following information:

{'\n'.join(relevant_texts)}

Question: {request.query}. And also provide 2 recommended questions closely relevant to the question asked.

Provide response in JSON format:
example1:
    {{
      "answer": "Here’s the explanation of ...",
      "recommendations": [
        "recommended question 1",
        "recommended question 2"
      ]
    }}

Extra information (use only when necessary):
- Ramesh Vayyavuru (Founder & CEO)
- Manohar Vayyavuru (Co-Founder and Managing Director)
"""
)
    try:
        client = OpenAI(
            api_key=OPENROUTER_API_KEY,
            base_url="https://openrouter.ai/api/v1"
        )
        response = client.chat.completions.create(
            model="x-ai/grok-4-fast:free",
            messages=[{"role": "user", "content": prompt}]
        )
        raw_text = response.choices[0].message.content
        parsed = json.loads(raw_text)
    except Exception as e:
        return {"query": request.query, "answer": f"Failed to get answer from OpenRouter: {str(e)}"}

    return {"query": request.query, **parsed}
    

# src/tools.py
import os
import base64
import numpy as np
import voyageai
from pymongo import MongoClient
from pathlib import Path
from PIL import Image
from dotenv import load_dotenv

load_dotenv()

voyage_client = voyageai.Client(api_key=os.getenv("VOYAGE_API_KEY"))
mongo_client  = MongoClient(os.getenv("MONGODB_URI"))
db            = mongo_client[os.getenv("MONGODB_DB")]
collection    = db[os.getenv("MONGODB_COLLECTION")]


def image_to_base64(img_path: str) -> str:
    """Convert image to base64 for passing to Gemini."""
    with open(img_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def cosine_similarity(vec1: list, vec2: list) -> float:
    """Compute cosine similarity between two vectors."""
    a = np.array(vec1)
    b = np.array(vec2)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def vector_search(query: str, top_k: int = 3) -> list[dict]:
    """
    Embed the query and retrieve the top_k most relevant document pages
    using cosine similarity (local MongoDB compatible).
    """
    print(f"\n  🔍 Vector search for: '{query}'")

    # Embed the query text using Voyage multimodal
    result = voyage_client.multimodal_embed(
        inputs=[[query]],
        model="voyage-multimodal-3",
        input_type="query",
    )
    query_embedding = result.embeddings[0]

    # Load all documents from MongoDB
    all_docs = list(collection.find(
        {},
        {"pdf_name": 1, "page_num": 1, "img_path": 1, "embedding": 1}
    ))

    if not all_docs:
        print("  ⚠ No documents found in MongoDB.")
        return []

    # Compute cosine similarity for each document
    scored = []
    for doc in all_docs:
        score = cosine_similarity(query_embedding, doc["embedding"])
        scored.append((score, doc))

    # Sort by score descending and take top_k
    scored.sort(key=lambda x: x[0], reverse=True)
    top_results = scored[:top_k]

    # Load images as base64 for Gemini
    enriched = []
    for score, doc in top_results:
        img_path = doc["img_path"]
        if Path(img_path).exists():
            enriched.append({
                "pdf_name"  : doc["pdf_name"],
                "page_num"  : doc["page_num"],
                "img_path"  : img_path,
                "img_base64": image_to_base64(img_path),
                "mime_type" : "image/png",
                "score"     : score,
            })
            print(f"  ✓ Retrieved: {doc['pdf_name']} page {doc['page_num']} (score: {score:.3f})")
        else:
            print(f"  ⚠ Image not found: {img_path}")

    return enriched


# Tool schema for Gemini function calling
TOOLS_SCHEMA = [
    {
        "name"       : "vector_search",
        "description": (
            "Search the document corpus to retrieve relevant pages "
            "based on a user query. Use this when the user asks questions "
            "about documents, reports, charts, or diagrams in the knowledge base."
        ),
        "parameters" : {
            "type"      : "object",
            "properties": {
                "query": {
                    "type"       : "string",
                    "description": "The search query to find relevant document pages",
                }
            },
            "required": ["query"],
        },
    }
]
# Multimodal AI Agent

A multimodal AI agent that can reason over documents containing text, charts, diagrams, and tables, built with Gemini, Voyage AI, and MongoDB.

## Architecture

- Gemini 2.5 Flash: multimodal LLM for reasoning
- Voyage Multimodal 3: VLM-based embedding model
- MongoDB: vector store for document embeddings
- ReAct pattern: reasoning and acting agent loop

## Features

- Ingest PDFs as page screenshots
- Semantic search over multimodal documents
- Direct image and chart analysis
- Short-term conversation memory
- Multi-turn chat interface

## Setup

python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env

## Usage

Add PDFs to data/pdfs/ then run:
python main.py

Choose option 1 to ingest, option 2 to chat.

## Environment Variables

GEMINI_API_KEY=your_gemini_key
VOYAGE_API_KEY=your_voyage_key
MONGODB_URI=mongodb://localhost:27017/
MONGODB_DB=multimodal_agent
MONGODB_COLLECTION=documents

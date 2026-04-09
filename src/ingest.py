# src/ingest.py
import os
import fitz  # PyMuPDF
import voyageai
from pymongo import MongoClient
from pathlib import Path
from dotenv import load_dotenv
from PIL import Image
import base64
import io
import time

load_dotenv()

# ── Clients ────────────────────────────────────────────────────────────────────
voyage_client = voyageai.Client(api_key=os.getenv("VOYAGE_API_KEY"))
mongo_client  = MongoClient(os.getenv("MONGODB_URI"))
db            = mongo_client[os.getenv("MONGODB_DB")]
collection    = db[os.getenv("MONGODB_COLLECTION")]

SCREENSHOTS_DIR = Path("data/screenshots")
PDFS_DIR        = Path("data/pdfs")
SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)


# ── Step 1: PDF → Screenshots ──────────────────────────────────────────────────
def pdf_to_screenshots(pdf_path: Path) -> list[dict]:
    """Convert each page of a PDF to a screenshot, return list of image info."""
    doc = fitz.open(pdf_path)
    pages = []

    for page_num in range(len(doc)):
        page = doc[page_num]

        # Render page at 2x resolution for better quality
        mat  = fitz.Matrix(2, 2)
        pix  = page.get_pixmap(matrix=mat)

        # Save screenshot
        img_filename = f"{pdf_path.stem}_page_{page_num + 1}.png"
        img_path     = SCREENSHOTS_DIR / img_filename
        pix.save(str(img_path))

        pages.append({
            "pdf_name"  : pdf_path.name,
            "page_num"  : page_num + 1,
            "img_path"  : str(img_path),
            "img_filename": img_filename,
        })

        print(f"  ✓ Saved screenshot: {img_filename}")

    doc.close()
    return pages


# ── Step 2: Screenshot → Base64 (for Voyage) ──────────────────────────────────
def image_to_base64(img_path: str) -> str:
    """Convert image file to base64 string."""
    with open(img_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


# ── Step 3: Embed screenshots with Voyage Multimodal ──────────────────────────
def embed_images(pages: list[dict]) -> list[dict]:
    """Generate multimodal embeddings for each screenshot."""
    print(f"\n  Embedding {len(pages)} pages with Voyage Multimodal 3...")

    pil_images = [Image.open(p["img_path"]) for p in pages]

    # Use batch size of 1 to respect 3 RPM free tier limit
    batch_size = 1
    all_embeddings = []

    for i in range(0, len(pil_images), batch_size):
        batch = pil_images[i:i + batch_size]
        result = voyage_client.multimodal_embed(
            inputs=[[img] for img in batch],
            model="voyage-multimodal-3",
            input_type="document",
        )
        all_embeddings.extend(result.embeddings)
        print(f"  ✓ Embedded page {i + 1}/{len(pil_images)}")

        # Wait 22 seconds between requests to respect 3 RPM limit
        if i + batch_size < len(pil_images):
            print(f"  ⏳ Waiting 22s (rate limit)...")
            time.sleep(22)

    for page, embedding in zip(pages, all_embeddings):
        page["embedding"] = embedding

    return pages


# ── Step 4: Store in MongoDB ───────────────────────────────────────────────────
def store_in_mongodb(pages: list[dict]) -> None:
    """Store embeddings + metadata in MongoDB."""
    docs = []
    for page in pages:
        docs.append({
            "pdf_name"    : page["pdf_name"],
            "page_num"    : page["page_num"],
            "img_path"    : page["img_path"],
            "img_filename": page["img_filename"],
            "embedding"   : page["embedding"],
        })

    if docs:
        collection.insert_many(docs)
        print(f"\n  ✓ Stored {len(docs)} documents in MongoDB")


# ── Step 5: Create Vector Search Index ────────────────────────────────────────
def create_vector_index() -> None:
    """Create MongoDB Atlas vector search index if it doesn't exist."""
    existing = list(db.list_collections(filter={"name": os.getenv("MONGODB_COLLECTION")}))
    
    index_name = "vector_index"
    try:
        collection.create_search_index({
            "name": index_name,
            "type": "vectorSearch",
            "definition": {
                "fields": [{
                    "type"          : "vector",
                    "path"          : "embedding",
                    "numDimensions" : 1024,
                    "similarity"    : "cosine",
                }]
            }
        })
        print(f"  ✓ Vector search index '{index_name}' created")
    except Exception as e:
        print(f"  ℹ Index may already exist: {e}")


# ── Main ingestion function ────────────────────────────────────────────────────
def ingest_all_pdfs() -> None:
    """Run the full ingestion pipeline for all PDFs in data/pdfs/."""
    pdf_files = list(PDFS_DIR.glob("*.pdf"))

    if not pdf_files:
        print("⚠  No PDFs found in data/pdfs/ — add some PDFs and rerun.")
        return

    print(f"Found {len(pdf_files)} PDF(s) to ingest\n")

    for pdf_path in pdf_files:
        print(f"Processing: {pdf_path.name}")
        print("-" * 50)

        # Check if already ingested
        existing = collection.find_one({"pdf_name": pdf_path.name})
        if existing:
            print(f"  ℹ Already ingested, skipping.\n")
            continue

        pages = pdf_to_screenshots(pdf_path)
        pages = embed_images(pages)
        store_in_mongodb(pages)
        print(f"  ✓ Done: {pdf_path.name}\n")

    print("Creating vector search index...")
    create_vector_index()
    print("\n✅ Ingestion complete!")


if __name__ == "__main__":
    ingest_all_pdfs()
# main.py
import uuid
import base64
from pathlib import Path
from src.agent import run_agent
from src.ingest import ingest_all_pdfs


def load_user_image(image_path: str) -> dict | None:
    """Load a local image to pass directly to the agent."""
    p = Path(image_path)
    if not p.exists():
        print(f"⚠ Image not found: {image_path}")
        return None
    with open(p, "rb") as f:
        data = base64.b64encode(f.read()).decode("utf-8")
    mime = "image/png" if p.suffix == ".png" else "image/jpeg"
    return {"img_base64": data, "mime_type": mime}


def chat_loop():
    """Simple terminal chat interface."""
    session_id = str(uuid.uuid4())
    print(f"\n🤖 Multimodal Agent ready! (session: {session_id[:8]}...)")
    print("Commands: 'quit' to exit | 'image:<path>' to analyze an image | 'new' for new session\n")

    while True:
        user_input = input("You: ").strip()
        if not user_input:
            continue

        if user_input.lower() == "quit":
            print("Goodbye!")
            break

        if user_input.lower() == "new":
            session_id = str(uuid.uuid4())
            print(f"  New session started: {session_id[:8]}...\n")
            continue

        # Check if user wants to analyze a local image
        user_image = None
        query      = user_input

        if user_input.startswith("image:"):
            parts      = user_input.split(" ", 1)
            image_path = parts[0].replace("image:", "")
            query      = parts[1] if len(parts) > 1 else "Please analyze this image."
            user_image = load_user_image(image_path)

        print("\nAgent thinking...\n")
        answer = run_agent(query, session_id, user_image=user_image)
        print(f"\nAgent: {answer}\n")
        print("-" * 60)


if __name__ == "__main__":
    print("1) Ingest documents  2) Chat with agent")
    choice = input("Choose (1/2): ").strip()

    if choice == "1":
        ingest_all_pdfs()
    elif choice == "2":
        chat_loop()
    else:
        print("Invalid choice")
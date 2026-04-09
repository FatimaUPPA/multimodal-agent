# src/memory.py
import os
from pymongo import MongoClient
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()

mongo_client = MongoClient(os.getenv("MONGODB_URI"))
db           = mongo_client[os.getenv("MONGODB_DB")]
memory_col   = db["conversation_memory"]


def get_history(session_id: str, max_turns: int = 10) -> list[dict]:
    """Retrieve the last N turns of conversation for a session."""
    history = memory_col.find_one({"session_id": session_id})
    if not history:
        return []
    turns = history.get("turns", [])
    # Return last max_turns turns
    return turns[-max_turns:]


def add_turn(session_id: str, role: str, content: str) -> None:
    """Append a single turn (user or assistant) to the session history."""
    turn = {
        "role"     : role,
        "content"  : content,
        "timestamp": datetime.utcnow().isoformat(),
    }
    memory_col.update_one(
        {"session_id": session_id},
        {
            "$push": {"turns": turn},
            "$set" : {"last_updated": datetime.utcnow().isoformat()},
        },
        upsert=True,
    )


def clear_session(session_id: str) -> None:
    """Clear all history for a session."""
    memory_col.delete_one({"session_id": session_id})
    print(f"  ✓ Session {session_id} cleared")
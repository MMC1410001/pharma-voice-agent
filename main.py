from dotenv import load_dotenv
import os
import uuid
import logging
import json
from pymongo import MongoClient
from pymongo.errors import PyMongoError
import threading
import asyncio
from datetime import datetime
from livekit import agents
from livekit.agents import AgentSession, Agent, RoomInputOptions, JobContext, WorkerOptions, cli
from livekit.agents import BackgroundAudioPlayer, AudioConfig, BuiltinAudioClip
from livekit.agents.voice import RunContext
from livekit.plugins import (
    openai,
    deepgram,
    noise_cancellation,
    silero,
    google
)
from livekit import api
import urllib.parse
import time
from livekit.agents import ConversationItemAddedEvent
import concurrent.futures
import threading
from datetime import datetime, timedelta
import re
import yaml

# ==== FastAPI imports ====
from fastapi import FastAPI, Request, Body, Query
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware

load_dotenv()

# ===================== LOGGING & ENVIRONMENT =====================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)

logger = logging.getLogger("acmevoice-acmeai")
logger.setLevel(logging.INFO)

# Force show our logs
for handler in logging.root.handlers:
    handler.setLevel(logging.INFO)

LIVEKIT_API_KEY = os.getenv("LIVEKIT_API_KEY")
LIVEKIT_API_SECRET = os.getenv("LIVEKIT_API_SECRET")
LIVEKIT_URL = os.getenv("LIVEKIT_URL")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# ===================== MONGODB CONNECTION =====================
MONGO_URI = os.getenv("MONGO_URI")

if not MONGO_URI:
    logger.error("❌ MONGO_URI must be set in .env")
    raise RuntimeError("Missing MONGO_URI")

try:
    mongo_client = MongoClient(MONGO_URI)
    mongo_db = mongo_client["acmeai_db"]

# Collections
    mapping_col = mongo_db["mapping"]              # room ↔ user mapping
    user_configs_col = mongo_db["user_configs"]    # per-user voice / prompt config
    transcripts_col = mongo_db["transcripts"]      # full saved transcripts per session
    analysis_col = mongo_db["analysis"]            # per-user latest analysis
    temp_transcripts_col = mongo_db["temp_transcripts"]  # in-progress transcripts per room

# Optional indexes for performance
    mapping_col.create_index("room_name", unique=True)
    user_configs_col.create_index("user_id", unique=True)
    transcripts_col.create_index("user_id")
    transcripts_col.create_index("room_name")
    transcripts_col.create_index("session_id", unique=True)
    analysis_col.create_index("user_id", unique=True)
    temp_transcripts_col.create_index("room_name", unique=True)
    temp_transcripts_col.create_index("user_id")
    temp_transcripts_col.create_index("timestamp")


    # Optional: ping
    mongo_client.admin.command("ping")
    logger.info("✅ Connected to MongoDB acmeai_db")
except Exception as e:
    logger.error(f"❌ Failed to connect to MongoDB: {e}", exc_info=True)
    raise


logger.info("=" * 60)
logger.info("🚀 ACMEVOICE VOICE AI - STARTING UP")
logger.info("=" * 60)

if not LIVEKIT_API_KEY or not LIVEKIT_API_SECRET:
    logger.error("❌ LIVEKIT_API_KEY and LIVEKIT_API_SECRET must be set!")
    raise RuntimeError("Missing LiveKit credentials")

if not LIVEKIT_URL:
    logger.error("❌ LIVEKIT_URL environment variable is REQUIRED!")
    logger.error("   Example: LIVEKIT_URL=wss://your-project.livekit.cloud")
    raise RuntimeError("Missing LIVEKIT_URL")

if not OPENAI_API_KEY:
    logger.error("❌ OPENAI_API_KEY must be set!")
    raise RuntimeError("Missing OpenAI API key")

os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = "accounts_key.json"

# ===================== CONFIGURATION MANAGEMENT =====================
DEFAULT_CONFIG = {
    "language": "en-IN",
    "voice_name": "en-IN-Chirp3-HD-Despina",
    "prompt": "You are **Acmevoice**, a warm, professional voice assistant for **Acmeai**.\n\nYour core role is to:\n- Speak with users about the offerings of Acmeai as a tech startup founded in 2024.\n- Speak in Hindi and/or English as per user's preference.\nStay polite, empathetic, and clear.",
    "greeting_message": "Hello! Welcome to Acmeai. I'm Acmevoice, your AI assistant."
}

# ===================== VOICE RESPONSE RULES FROM YAML =====================

def load_voice_rules_from_yaml(file_path: str = "voice_rules.yaml") -> str:
    """Load voice_response_rules from a YAML file."""
    try:
        with open(file_path, "r", encoding="utf-8") as file:
            config = yaml.safe_load(file) or {}
            rules = config.get("voice_response_rules", "")
            if not rules:
                logger.warning(
                    f"'voice_response_rules' key missing or empty in '{file_path}'. "
                    "No extra voice rules will be applied."
                )
            else:
                logger.info(f"✅ Loaded voice_response_rules from '{file_path}'")
            return rules
    except FileNotFoundError:
        logger.error(
            f"Voice rules file '{file_path}' not found. "
            "No extra voice rules will be applied."
        )
        return ""
    except Exception as e:
        logger.error(
            f"Error loading voice_response_rules from YAML: {e}. "
            "No extra voice rules will be applied."
        )
        return ""

def load_arabic_rules_from_yaml(file_path: str = "arabic_rules.yaml") -> str:
    """Load Arabic override rules from YAML."""
    try:
        with open(file_path, "r", encoding="utf-8") as file:
            config = yaml.safe_load(file) or {}
            rules = config.get("arabic_override", "")
            if not rules:
                logger.warning(
                    f"'arabic_override' key missing or empty in '{file_path}'. "
                    "No Arabic override rules will be applied."
                )
            else:
                logger.info(f"✅ Loaded arabic_override from '{file_path}'")
            return rules
    except FileNotFoundError:
        logger.error(
            f"Arabic rules file '{file_path}' not found. "
            "Arabic overrides will NOT be applied."
        )
        return ""
    except Exception as e:
        logger.error(
            f"Error loading arabic_override from YAML: {e}. "
            "Arabic overrides will NOT be applied."
        )
        return ""


VOICE_RESPONSE_RULES = load_voice_rules_from_yaml()
ARABIC_OVERRIDE_RULES = load_arabic_rules_from_yaml()

#logger.info("Agent response rules loaded from YAML")


CONFIG_DIR = "user_configs"
TRANSCRIPTS_DIR = "user_transcripts"
_config_lock = threading.Lock()

def ensure_config_dir():
    if not os.path.exists(CONFIG_DIR):
        os.makedirs(CONFIG_DIR)
        logger.info(f"📁 Created directory: {CONFIG_DIR}")
    if not os.path.exists(TRANSCRIPTS_DIR):
        os.makedirs(TRANSCRIPTS_DIR)
        logger.info(f"📁 Created directory: {TRANSCRIPTS_DIR}")

def get_user_config_path(user_id):
    return os.path.join(CONFIG_DIR, f"{user_id}_config.json")

def get_user_transcript_path(user_id, session_id):
    return os.path.join(TRANSCRIPTS_DIR, f"{user_id}_{session_id}_transcript.json")

def get_user_analysis_path(user_id):
    return os.path.join(TRANSCRIPTS_DIR, f"{user_id}_analysis.json")

def load_user_config_from_file(user_id):
    """Load user config from MongoDB; fallback to DEFAULT_CONFIG."""
    try:
        if not user_id:
            logger.warning("[Config] ⚠️ load_user_config_from_file called with empty user_id")
            return DEFAULT_CONFIG.copy()

        doc = user_configs_col.find_one({"user_id": user_id})
        if doc:
            config = {
                "language": doc.get("language", DEFAULT_CONFIG["language"]),
                "voice_name": doc.get("voice_name", DEFAULT_CONFIG["voice_name"]),
                "prompt": doc.get("prompt", DEFAULT_CONFIG["prompt"]),
                "greeting_message": doc.get("greeting_message", DEFAULT_CONFIG["greeting_message"]),
            }
            logger.info(f"[Config] ✅ Loaded config for user {user_id} from Mongo")
            logger.info(f"[Config]    Voice: {config.get('voice_name')}")
            logger.info(f"[Config]    Greeting: {config.get('greeting_message', '')[:50]}...")
            return config

        logger.info(f"[Config] ℹ️ No config in Mongo for user {user_id}, using DEFAULT_CONFIG")
        return DEFAULT_CONFIG.copy()

    except Exception as e:
        logger.error(f"[Config] ❌ Mongo load error for {user_id}: {e}", exc_info=True)
        return DEFAULT_CONFIG.copy()

def save_user_config_to_file(user_id, config):
    """Save user config to MongoDB."""
    if not user_id or not isinstance(config, dict):
        logger.error(f"[Config] ❌ Invalid user_id or config: user_id={user_id}")
        return

    try:
        doc = {
            "user_id": user_id,
            "language": config.get("language", DEFAULT_CONFIG["language"]),
            "voice_name": config.get("voice_name", DEFAULT_CONFIG["voice_name"]),
            "prompt": config.get("prompt", DEFAULT_CONFIG["prompt"]),
            "greeting_message": config.get("greeting_message", DEFAULT_CONFIG["greeting_message"]),
            "updated_at": datetime.utcnow(),
        }

        user_configs_col.update_one(
            {"user_id": user_id},
            {"$set": doc},
            upsert=True,
        )

        logger.info(f"[Config] ✅ Saved config for user {user_id} to Mongo")
        logger.info(f"[Config]    Voice: {doc.get('voice_name')}")
    except Exception as e:
        logger.error(f"[Config] ❌ Mongo save error for {user_id}: {e}", exc_info=True)

def save_transcript(user_id, session_id, transcript_doc, room_name=None):
    """
    Save final transcript for a session into MongoDB.
    transcript_doc is expected to be:
    {
        "session_id": str,
        "timestamp": ISO str,
        "transcript": [ { speaker, message, timestamp? }, ... ]
    }
    """
    if not user_id or not session_id or not isinstance(transcript_doc, dict):
        logger.error(f"[Transcript] ❌ Invalid args to save_transcript: user_id={user_id}, session_id={session_id}")
        return

    try:
        # Parse timestamp
        ts_str = transcript_doc.get("timestamp")
        try:
            ts = datetime.fromisoformat(ts_str) if ts_str else datetime.utcnow()
        except Exception:
            ts = datetime.utcnow()

        doc = {
            "_id": session_id,
            "session_id": session_id,
            "user_id": user_id,
            "room_name": room_name,
            "created_at": ts,
            "transcript": transcript_doc.get("transcript", []),
        }

        transcripts_col.replace_one({"_id": session_id}, doc, upsert=True)
        logger.info(
            f"[Transcript] ✅ Saved session transcript to Mongo for user={user_id}, "
            f"session={session_id}, items={len(doc['transcript'])}"
        )
    except Exception as e:
        logger.error(f"[Transcript] ❌ Mongo save error for session {session_id}: {e}", exc_info=True)

def save_analysis(user_id, analysis):
    """Save analysis (MOM, summary, actions) to MongoDB.
    mom: list[str]
    summary: str
    actions: list[str]
    """
    if not user_id or not isinstance(analysis, dict):
        logger.error(f"[Analysis] ❌ Invalid user_id or analysis: user_id={user_id}")
        return

    try:
        mom = analysis.get("mom", [])
        if isinstance(mom, str):
            mom = [m.strip() for m in mom.split("\n") if m.strip()]
        elif not isinstance(mom, list):
            mom = []

        actions = analysis.get("actions", [])
        if isinstance(actions, str):
            actions = [a.strip() for a in actions.split("\n") if a.strip()]
        elif not isinstance(actions, list):
            actions = []

        summary = analysis.get("summary", "")
        if not isinstance(summary, str):
            summary = str(summary)

        doc = {
            "user_id": user_id,
            "mom": mom,
            "summary": summary,
            "actions": actions,
            "updated_at": datetime.utcnow(),
        }

        analysis_col.update_one(
            {"user_id": user_id},
            {"$set": doc},
            upsert=True,
        )

        logger.info(f"[Analysis] ✅ Saved analysis for user {user_id} to Mongo")
    except Exception as e:
        logger.error(f"[Analysis] ❌ Mongo save error for {user_id}: {e}", exc_info=True)


def load_analysis(user_id):
    """Load analysis from MongoDB, or return empty structure.
    Always returns mom as list[str], summary as str, actions as list[str].
    """
    if not user_id:
        logger.error("[Analysis] ❌ load_analysis called with empty user_id")
        return {"mom": [], "summary": "", "actions": []}

    try:
        doc = analysis_col.find_one({"user_id": user_id})
        if doc:
            logger.info(f"[Analysis] ✅ Loaded analysis for user {user_id} from Mongo")

            mom = doc.get("mom", [])
            if isinstance(mom, str):
                mom = [m.strip() for m in mom.split("\n") if m.strip()]
            elif not isinstance(mom, list):
                mom = []

            actions = doc.get("actions", [])
            if isinstance(actions, str):
                actions = [a.strip() for a in actions.split("\n") if a.strip()]
            elif not isinstance(actions, list):
                actions = []

            summary = doc.get("summary", "")
            if not isinstance(summary, str):
                summary = str(summary)

            return {
                "mom": mom,
                "summary": summary,
                "actions": actions,
            }

        logger.info(f"[Analysis] ℹ️ No analysis found for user {user_id}, returning empty")
        return {"mom": [], "summary": "", "actions": []}
    except Exception as e:
        logger.error(f"[Analysis] ❌ Mongo load error for {user_id}: {e}", exc_info=True)
        return {"mom": [], "summary": "", "actions": []}

# ===================== ANALYSIS GENERATION (SYNC) =====================
def generate_analysis_from_transcript_sync(transcript_text: str) -> dict:
    """Synchronous version for use inside HTTP routes.
    Now returns:
      mom: List[str]
      summary: str
      actions: List[str]
    """
    try:
        from openai import OpenAI
        client = OpenAI(api_key=OPENAI_API_KEY)

        prompt = f"""Analyze the following conversation transcript and provide:
1. Minutes of Meeting (MOM): list of key discussion points and important details from the conversation. 
   MOM MUST be an array of short bullet points (strings).
2. Summary: Brief overview of the entire conversation as a single paragraph string.
3. Actions: List of action items or next steps (if any) to be taken by acmeai team. MUST be an array of strings.

Format your response as JSON with exactly these keys: "mom", "summary", "actions".
The mom field must be an array of strings.
The actions field must be an array of strings.

Example response format:
{{
    "mom": [
        "Discussed project goals and timeline",
        "Clarified feature requirements for the next sprint"
    ],
    "summary": "Brief summary of the entire conversation in 2-3 sentences.",
    "actions": [
        "Send updated proposal to the client",
        "Schedule follow-up meeting for next Tuesday"
    ]
}}

Transcript:
{transcript_text}

Respond ONLY with valid JSON, no additional text."""

        logger.info("[Analysis-sync] 🤖 Generating analysis via OpenAI...")

        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
            max_tokens=500
        )

        response_text = response.choices[0].message.content
        logger.info(f"[Analysis-sync] Response length: {len(response_text)} chars")

        analysis = json.loads(response_text)

        # ---- Normalize MOM to list of strings ----
        raw_mom = analysis.get("mom", [])
        mom_list: list[str] = []

        if isinstance(raw_mom, list):
            mom_list = [str(item).strip() for item in raw_mom if str(item).strip()]
        elif isinstance(raw_mom, str):
            # In case model still returns a single string, try splitting into bullets
            parts = re.split(r"[\n\r]+|•|-|\*", raw_mom)
            mom_list = [p.strip(" •-*").strip() for p in parts if p.strip(" •-*").strip()]
        else:
            mom_list = []

        # ---- Normalize actions to list of strings ----
        raw_actions = analysis.get("actions", [])
        actions_list: list[str] = []

        if isinstance(raw_actions, list):
            actions_list = [str(item).strip() for item in raw_actions if str(item).strip()]
        elif isinstance(raw_actions, str):
            parts = re.split(r"[\n\r]+|•|-|\*", raw_actions)
            actions_list = [p.strip(" •-*").strip() for p in parts if p.strip(" •-*").strip()]
        else:
            actions_list = []

        summary_text = analysis.get("summary", "")
        if not isinstance(summary_text, str):
            summary_text = str(summary_text)

        logger.info("[Analysis-sync] ✅ Generated successfully")

        return {
            "mom": mom_list,
            "summary": summary_text.strip(),
            "actions": actions_list
        }

    except json.JSONDecodeError as e:
        logger.error(f"[Analysis-sync] ❌ JSON parse error: {e}")
        return {"mom": [], "summary": "", "actions": []}
    except Exception as e:
        logger.error(f"[Analysis-sync] ❌ Error: {e}", exc_info=True)
        return {"mom": [], "summary": "", "actions": []}

def run_analysis_background(user_id: str, room_name: str, transcript: list[dict]):
    """
    Run analysis generation in a background thread.
    Called from shutdown_hook so we don't block the LiveKit worker.
    """
    try:
        if not user_id or not transcript:
            logger.warning(
                f"[Analysis-bg] ⚠️ Skipping background analysis "
                f"(user_id={user_id}, transcript_len={len(transcript)})"
            )
            return
        
        # If user never spoke, do not generate/summarize anything
        if not user_has_spoken(transcript):
            logger.info(
                f"[Analysis-bg] ℹ️ No user speech detected for user={user_id}, room={room_name}. "
                "Skipping analysis generation."
            )
            return

        logger.info(
            f"[Analysis-bg] 🤖 Starting background analysis for "
            f"user={user_id}, room={room_name}, items={len(transcript)}"
        )

        # Build plain text from transcript
        transcript_text = "\n".join(
            f"{t.get('speaker', 'User')}: {t.get('message', '')}"
            for t in transcript
        )

        # Generate analysis synchronously (but in background thread)
        analysis = generate_analysis_from_transcript_sync(transcript_text)

        # Save to Mongo (overwrites previous analysis)
        save_analysis(user_id, analysis)

        logger.info(
            f"[Analysis-bg] ✅ Background analysis saved for user={user_id}, room={room_name}"
        )

    except Exception as e:
        logger.error(
            f"[Analysis-bg] ❌ Error during background analysis for user={user_id}, room={room_name}: {e}",
            exc_info=True,
        )

def user_has_spoken(transcript: list[dict]) -> bool:
    """
    Returns True if there is at least one non-empty message from the user.
    We detect this via speaker == "User" (as set in transcript builders).
    """
    if not transcript:
        return False

    for item in transcript:
        try:
            if item.get("speaker") == "User" and str(item.get("message", "")).strip():
                return True
        except Exception:
            continue

    return False



# ===================== ROOM-TO-USER MAPPING (MONGODB) =====================

def set_room_user(room_name: str, user_id: str) -> bool:
    """
    Map room to user_id in MongoDB.
    Stores one document per room in the 'mapping' collection.
    {
      room_name: str,
      user_id: str,
      updated_at: datetime
    }
    """
    if not room_name or not user_id:
        logger.error(f"[Mapping] ❌ Invalid parameters: room={room_name}, user={user_id}")
        return False

    try:
        result = mapping_col.update_one(
            {"room_name": room_name},
            {
                "$set": {
                    "room_name": room_name,
                    "user_id": user_id,
                    "updated_at": datetime.utcnow(),
                }
            },
            upsert=True,
        )

        logger.info(
            f"[Mapping] 📌 Mongo: '{room_name}' → '{user_id}' "
            f"(matched={result.matched_count}, upserted_id={result.upserted_id})"
        )
        return True
    except PyMongoError as e:
        logger.error(f"[Mapping] ❌ Mongo error in set_room_user: {e}", exc_info=True)
        return False
    except Exception as e:
        logger.error(f"[Mapping] ❌ Unexpected error in set_room_user: {e}", exc_info=True)
        return False


def get_user_id_for_room(room_name: str) -> str | None:
    """
    Fetch user_id for a room from MongoDB.
    """
    if not room_name:
        logger.error("[Mapping] ❌ Invalid room_name")
        return None

    try:
        doc = mapping_col.find_one({"room_name": room_name})
        if not doc:
            logger.warning(f"[Mapping] ⚠️ Room '{room_name}' not found in Mongo")
            return None

        user_id = doc.get("user_id")
        logger.info(f"[Mapping] ✅ Mongo: '{room_name}' → '{user_id}'")
        return user_id
    except PyMongoError as e:
        logger.error(f"[Mapping] ❌ Mongo error in get_user_id_for_room: {e}", exc_info=True)
        return None
    except Exception as e:
        logger.error(f"[Mapping] ❌ Unexpected error in get_user_id_for_room: {e}", exc_info=True)
        return None

# ===================== SHARED TRANSCRIPT STORAGE =====================
# ===================== SHARED TRANSCRIPT STORAGE (MONGODB) =====================
# Schema in temp_transcripts collection:
# {
#   _id: room_name,
#   room_name: str,
#   user_id: str | None,
#   transcript: [ { speaker, message, timestamp }, ... ],
#   timestamp: datetime (last updated),
#   count: int
# }

_room_transcripts_cache = {}
_room_transcripts_lock = threading.Lock()


def save_temp_transcript(room_name: str, transcript: list):
    """Save transcript for a room into MongoDB (temp_transcripts collection)."""
    if not room_name or not transcript:
        logger.warning("[TempTranscript] ⚠️ Empty room_name or transcript, skipping save")
        return False

    try:
        user_id = get_user_id_for_room(room_name)

        doc = {
            "_id": room_name,
            "room_name": room_name,
            "user_id": user_id,
            "transcript": transcript,
            "timestamp": datetime.utcnow(),
            "count": len(transcript),
        }

        temp_transcripts_col.replace_one({"_id": room_name}, doc, upsert=True)
        logger.info(
            f"[TempTranscript] ✅ Saved {len(transcript)} items for room {room_name} (user={user_id})"
        )
        return True
    except PyMongoError as e:
        logger.error(f"[TempTranscript] ❌ Mongo save error: {e}", exc_info=True)
        return False
    except Exception as e:
        logger.error(f"[TempTranscript] ❌ Unexpected save error: {e}", exc_info=True)
        return False


def append_to_room_transcript(room_name: str, entry: dict):
    """
    Append a single message to the in-memory transcript and flush to MongoDB.
    Called from the conversation_item_added listener.
    """
    if not room_name or not entry:
        return

    try:
        with _room_transcripts_lock:
            current = _room_transcripts_cache.get(room_name, [])
            current.append(entry)
            _room_transcripts_cache[room_name] = current

            save_temp_transcript(room_name, current)
    except Exception as e:
        logger.error(f"[RoomTranscript] ❌ Error appending message: {e}", exc_info=True)


def load_temp_transcript_with_retry(room_name: str, max_retries: int = 5, delay: float = 1.0):
    """
    Load transcript for a room from MongoDB with retries (to match old behavior).
    After loading, the document is removed from the collection.
    Returns list of transcript items.
    """
    if not room_name:
        logger.error("[TempTranscript] ❌ load_temp_transcript_with_retry called with empty room_name")
        return []

    for attempt in range(max_retries):
        try:
            doc = temp_transcripts_col.find_one({"_id": room_name})
            if doc and doc.get("transcript"):
                transcript = doc["transcript"]
                logger.info(
                    f"[TempTranscript] ✅ Loaded {len(transcript)} items for room {room_name} (attempt {attempt + 1})"
                )

                # Delete after reading (was deleting from JSON before)
                temp_transcripts_col.delete_one({"_id": room_name})
                return transcript

            if attempt < max_retries - 1:
                logger.warning(
                    f"[TempTranscript] ⚠️ No transcript found yet for room {room_name} "
                    f"(attempt {attempt + 1}/{max_retries}), retrying..."
                )
                time.sleep(delay)
            else:
                logger.error(
                    f"[TempTranscript] ❌ No transcript found for room {room_name} after {max_retries} retries"
                )
                return []

        except PyMongoError as e:
            logger.error(f"[TempTranscript] ❌ Mongo error on attempt {attempt + 1}: {e}", exc_info=True)
            if attempt < max_retries - 1:
                time.sleep(delay)
            else:
                return []
        except Exception as e:
            logger.error(f"[TempTranscript] ❌ Unexpected error on attempt {attempt + 1}: {e}", exc_info=True)
            if attempt < max_retries - 1:
                time.sleep(delay)
            else:
                return []

    return []


def get_latest_transcript_for_user(user_id: str):
    """
    Find the most recent transcript in temp_transcripts (Mongo)
    that belongs to this user (using user_id on the doc).
    Returns (room_name, transcript_list) or (None, []).
    """
    if not user_id:
        logger.error("[LatestTranscript] ❌ user_id is empty")
        return None, []

    try:
        cursor = (
            temp_transcripts_col.find({"user_id": user_id})
            .sort("timestamp", -1)
            .limit(1)
        )

        docs = list(cursor)
        if not docs:
            logger.warning(f"[LatestTranscript] ⚠️ No temp transcript entries found for user {user_id}")
            return None, []

        doc = docs[0]
        room_name = doc.get("room_name")
        transcript = doc.get("transcript", [])

        logger.info(
            f"[LatestTranscript] ✅ Found latest transcript for user {user_id} "
            f"in room {room_name} with {len(transcript)} items"
        )

        return room_name, transcript

    except PyMongoError as e:
        logger.error(f"[LatestTranscript] ❌ Mongo error: {e}", exc_info=True)
        return None, []
    except Exception as e:
        logger.error(f"[LatestTranscript] ❌ Unexpected error: {e}", exc_info=True)
        return None, []

# ===================== BUILD TRANSCRIPT FROM SESSION HISTORY =====================
def build_transcript_from_history(session: AgentSession) -> list:
    """Extract full user/assistant turns from LiveKit session history"""
    try:
        hist = session.history.to_dict()
        items = hist.get("items", [])
        transcript = []

        logger.info(f"[Transcript] Processing {len(items)} history items")

        for item in items:
            role = item.get("role")
            content = item.get("content")

            if not role or role not in ("user", "assistant"):
                continue

            text = ""
            if isinstance(content, str):
                text = content.strip()
            elif isinstance(content, list):
                for elem in content:
                    if isinstance(elem, dict):
                        elem_text = elem.get("text", "")
                        if isinstance(elem_text, str):
                            text += elem_text
                    elif isinstance(elem, str):
                        text += elem
                text = text.strip()

            if text:
                transcript.append({
                    "speaker": "User" if role == "user" else "Acmevoice",
                    "message": text
                })
                logger.info(f"[Transcript] Added {role}: {text[:60]}...")

        logger.info(f"[Transcript] ✅ Built {len(transcript)} items from session history")
        return transcript
    except Exception as e:
        logger.error(f"[Transcript] ❌ Build error: {e}", exc_info=True)
        return []
    
# ===================== BACKGROUND CLEANUP JOB =====================
# ===================== SIMPLE FULL CLEANUP TASK =====================

def cleanup_all_collections():
    while True:
        try:
            logger.info("🧹 [CLEANUP] Running FULL cleanup (every 4 hours)...")

            temp_transcripts_col.delete_many({})
            logger.info("🧹 Cleared: temp_transcripts_col")

            mapping_col.delete_many({})
            logger.info("🧹 Cleared: mapping_col")

            # transcripts_col.delete_many({})
            # logger.info("🧹 Cleared: transcripts_col")

            analysis_col.delete_many({})
            logger.info("🧹 Cleared: analysis_col")

            user_configs_col.delete_many({})
            logger.info("🧹 Cleared: user_configs_col")

            logger.info("🧹 [CLEANUP] Full cleanup complete.")

        except Exception as e:
            logger.error(f"❌ [CLEANUP] Error during cleanup: {e}", exc_info=True)

        # Sleep for 4 hours
        time.sleep(14400)

# start cleanup thread
# cleanup_thread = threading.Thread(target=cleanup_all_collections, daemon=True)
# cleanup_thread.start()
# logger.info("🧹 Full cleanup background job started (every 2 mins)")


# ===================== FASTAPI APP =====================
app = FastAPI()

# CORS: mirrors Flask-CORS(*, origins="*")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Simple request/response logging similar to Flask before_request/after_request
@app.middleware("http")
async def log_requests_middleware(request: Request, call_next):
    logger.info(f"[FastAPI] 📨 {request.method} {request.url.path}")
    if request.query_params:
        logger.info(f"[FastAPI]    Query: {dict(request.query_params)}")
    response = await call_next(request)
    logger.info(f"[FastAPI] 📤 {request.method} {request.url.path} → {response.status_code}")
    return response

# Thread pool (kept as in original)
executor = concurrent.futures.ThreadPoolExecutor(max_workers=4)

def async_save_mapping(room_name, user_id):
    """Background task to save mapping without blocking"""
    try:
        success = set_room_user(room_name, user_id)
        if success:
            logger.info(f"[AsyncMapping] Saved: {room_name} → {user_id}")
        else:
            logger.error(f"[AsyncMapping] FAILED to save: {room_name} → {user_id}")
    except Exception as e:
        logger.error(f"[AsyncMapping] Exception: {e}", exc_info=True)

# ===================== ROUTES =====================

@app.get("/health")
def health():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "service": "acmevoice-acmeai",
        "timestamp": datetime.now().isoformat()
    }

@app.get("/getToken")
def get_token(
    request: Request,
    identity: str | None = Query(None),
    name: str | None = Query("User"),
    user_id: str | None = Query(None),
    room_name: str | None = Query(None, alias="room"),
):
    start_time = time.time()
    logger.info("=" * 60)
    logger.info("TOKEN REQUEST")

    identity = identity or f"user-{uuid.uuid4()}"
    name = name or "User"

    logger.info(f"   Identity: {identity}")
    logger.info(f"   Name: {name}")
    logger.info(f"   Room (from frontend): {room_name}")
    logger.info(f"   User ID: {user_id}")

    if not user_id:
        return JSONResponse(
            status_code=400,
            content={"status": "error", "message": "user_id is REQUIRED"},
        )

    if not room_name:
        room_name = f"room-{uuid.uuid4().hex[:8]}"
        logger.info(f"   Generated NEW room: {room_name}")
    else:
        logger.info(f"   Using EXISTING room from frontend: {room_name}")

    # Save mapping (synchronously, as before)
    success = set_room_user(room_name, user_id)
    if success:
        logger.info(f"[Mapping] 📌 Saved mapping: {room_name} → {user_id}")
    else:
        logger.error(f"[Mapping] ❌ FAILED to save mapping for {room_name} → {user_id}")

    # Load config
    config = load_user_config_from_file(user_id)
    logger.info(f"   Config loaded in {(time.time() - start_time)*1000:.1f}ms")

    # Generate token
    token = api.AccessToken(LIVEKIT_API_KEY, LIVEKIT_API_SECRET) \
        .with_identity(identity) \
        .with_name(name) \
        .with_grants(api.VideoGrants(
            room_join=True,
            room=room_name,
            can_publish=True,
            can_subscribe=True,
            can_publish_data=True
        ))
    jwt = token.to_jwt()

    logger.info(f"   Token generated for room: {room_name}")
    logger.info(f"   Total time: {(time.time() - start_time)*1000:.1f}ms")
    logger.info("=" * 60)

    return {
        "status": "success",
        "room": room_name,
        "token": jwt,
        "user_id": user_id,
        "url": LIVEKIT_URL,
    }

@app.get("/config")
def get_config(user_id: str = Query(...)):
    """GET /config → Fetch config"""
    try:
        logger.info(f"[GET /config] Fetching config for user {user_id}")
        current_config = load_user_config_from_file(user_id)
        analysis = load_analysis(user_id)

        return {
            "status": "success",
            "user_id": user_id,
            "data": current_config,
            "analysis": analysis,
        }
    except Exception as e:
        logger.error(f"[GET /config] Error: {str(e)}")
        return JSONResponse(
            status_code=500,
            content={"status": "error", "message": str(e)},
        )

@app.post("/config")
def update_config(payload: dict = Body(...)):
    try:
        user_id = payload.get("user_id")

        if not user_id:
            return JSONResponse(
                status_code=400,
                content={"status": "error", "message": "user_id is required"},
            )

        logger.info(f"[POST /config] ⚙️ Updating config for user {user_id}")
        logger.info(f"   Incoming payload: {payload}")

        existing_config = load_user_config_from_file(user_id)

        new_config = {
            "language": payload.get("language", existing_config.get("language")),
            "voice_name": payload.get("voice_name", existing_config.get("voice_name")),
            "prompt": payload.get("prompt", existing_config.get("prompt")),
            "greeting_message": payload.get("greeting_message", existing_config.get("greeting_message")),
        }

        logger.info(f"[POST /config] 🔁 Merged config for {user_id}: {new_config}")

        save_user_config_to_file(user_id, new_config)
        logger.info(f"[POST /config] ✅ Config saved successfully for user {user_id}")
        logger.info(f"Updated config for user {user_id}: {new_config}")

        return {
            "status": "success",
            "message": "Configuration updated",
            "user_id": user_id,
            "data": new_config,
        }

    except Exception as e:
        logger.error(f"[POST /config] Error: {str(e)}", exc_info=True)
        return JSONResponse(
            status_code=500,
            content={"status": "error", "message": str(e)},
        )

@app.post("/session_end")
def session_end(payload: dict = Body(...)):
    try:
        user_id = payload.get("user_id")
        room_name = payload.get("room_name")

        if not user_id:
            return JSONResponse(
                status_code=400,
                content={"status": "error", "message": "user_id is required"},
            )

        logger.info("=" * 60)
        logger.info("🔴 SESSION END FETCH")
        logger.info(f"   User ID: {user_id}")
        logger.info(f"   Room   : {room_name}")
        logger.info("=" * 60)

        # 1) Try to get transcript for this room from temp_transcripts (Mongo)
        transcript = []
        if room_name:
            logger.info(
                f"[session_end] 🔍 Trying temp transcript for room {room_name}..."
            )
            transcript = load_temp_transcript_with_retry(
                room_name, max_retries=5, delay=0.5
            )

        # 2) If nothing for that room, try "latest transcript for this user"
        if not transcript:
            logger.warning(
                f"[session_end] ⚠️ No transcript found for room {room_name}, "
                f"trying latest transcript for user {user_id}"
            )
            fallback_room, fallback_transcript = get_latest_transcript_for_user(user_id)
            if fallback_room and fallback_transcript:
                logger.info(
                    f"[session_end] 🔄 Using fallback room {fallback_room} for user {user_id}"
                )
                room_name = fallback_room
                transcript = fallback_transcript

        # 3) If we DO have a transcript → generate FRESH analysis and overwrite
        if transcript:
            logger.info(
                f"[session_end] 📝 Loaded {len(transcript)} transcript items for analysis (room={room_name})"
            )

            # Check if the user actually spoke
            if not user_has_spoken(transcript):
                logger.info(
                    f"[session_end] ℹ️ No user speech detected in transcript for user={user_id}, room={room_name}. "
                    "Returning 'no conversation' response."
                )
                return {
                    "status": "no_data",
                    "message": "No analysis data available. No conversation took place",
                    "user_id": user_id,
                    "analysis": {
                        "mom": ["No conversation took place"],
                        "summary": "No conversation took place",
                        "actions": ["No conversation took place"],
                    },
                }

            # Build plain text from transcript
            transcript_text = "\n".join(
                f"{t.get('speaker', 'User')}: {t.get('message', '')}"
                for t in transcript
            )

            # Generate analysis synchronously
            logger.info("[session_end] 🤖 Generating analysis from transcript (sync)...")
            analysis = generate_analysis_from_transcript_sync(transcript_text)

            # Save for future calls (overwrites previous analysis)
            save_analysis(user_id, analysis)
            logger.info("[session_end] ✅ Analysis saved and returned (fresh from transcript)")

            return {
                "status": "success",
                "message": "Session analysis generated from transcript",
                "user_id": user_id,
                "analysis": analysis,
            }

        # 4) If we STILL have no transcript, fall back to existing analysis (if any)
        logger.warning(
            f"[session_end] ⚠️ No transcript data available for user {user_id}, "
            "falling back to existing analysis (if present)"
        )

        analysis = load_analysis(user_id)
        if analysis and (
            analysis.get("mom") or analysis.get("summary") or analysis.get("actions")
        ):
            return {
                "status": "success",
                "message": "Existing analysis returned (no new transcript available)",
                "user_id": user_id,
                "analysis": analysis,
            }

        # 5) Nothing at all
        return {
            "status": "failed",
            "message": "No analysis available yet or conversation was empty",
            "user_id": user_id,
            "analysis": {
                "mom": "",
                "summary": "",
                "actions": [],
            },
        }

    except Exception as e:
        logger.error(f"[session_end] ❌ Error: {str(e)}", exc_info=True)
        return JSONResponse(
            status_code=500,
            content={"status": "error", "message": str(e)},
        )

# ===================== AGENT CLASS =====================
class Assistant(Agent):
    """Modified to support real-time config loading"""
    def __init__(self, user_id: str, room_name: str) -> None:
        self.user_id = user_id
        self.room_name = room_name

        initial_config = load_user_config_from_file(user_id)
        prompt = initial_config.get("prompt", DEFAULT_CONFIG["prompt"])

        # Append server-side voice constraints so frontend cannot bypass them
        final_prompt = f"{prompt.strip()}\n\n{VOICE_RESPONSE_RULES.strip()}"
        lang_detection = initial_config.get('language')

        if isinstance(lang_detection, str) and lang_detection == "ar-XA":
            if ARABIC_OVERRIDE_RULES:
                final_prompt = f"{final_prompt}\n\n{ARABIC_OVERRIDE_RULES.strip()}"
                logger.info("[Agent] Arabic override rules applied from YAML")
            else:
                logger.warning("[Agent] Arabic override requested but YAML rules missing!")
        logger.info(f"[Agent] Creating assistant for room {room_name}, user {user_id}")
        logger.info(f"[Agent]    Using prompt: {prompt[:60]}...")
        # logger.info(f"[Agent]    Final prompt with voice rules: {final_prompt}...") #log  to view final prompt(F.E. Base Prompt + voice rules)
        super().__init__(instructions=final_prompt)

# ===================== ENTRYPOINT (LiveKit) =====================
async def entrypoint(ctx: JobContext):
    """Entrypoint called each time a new LiveKit job/session starts."""
    room_name = ctx.room.name

    logger.info("=" * 60)
    logger.info("🎤 NEW SESSION STARTING")
    logger.info(f"   Room: {room_name}")

    user_id = get_user_id_for_room(room_name)
    if not user_id:
        logger.error(f"❌ CRITICAL: No user_id found for room {room_name}!")
        logger.error(f"   This means /getToken wasn't called properly")
        logger.error(f"   Using 'default' as fallback")
        user_id = "default"

    config = load_user_config_from_file(user_id)

    logger.info(f"   User: {user_id}")
    logger.info(f"   Language: {config.get('language')}")
    logger.info(f"   Voice: {config.get('voice_name')}")
    logger.info(f"   Greeting: {config.get('greeting_message', '')[:50]}...")
    logger.info("=" * 60)

    await ctx.connect()
    logger.info("[Session] ✅ Connected to room")

    background_audio = BackgroundAudioPlayer(
        ambient_sound=AudioConfig(BuiltinAudioClip.OFFICE_AMBIENCE, volume=1.5),
        thinking_sound=[
            AudioConfig(BuiltinAudioClip.KEYBOARD_TYPING, volume=0.8),
            AudioConfig(BuiltinAudioClip.KEYBOARD_TYPING2, volume=0.7),
        ],
    )

    language = config.get("language", DEFAULT_CONFIG["language"])
    voice_name = config.get("voice_name", DEFAULT_CONFIG["voice_name"])
    greeting = config.get("greeting_message", DEFAULT_CONFIG["greeting_message"])

    session = AgentSession(
        llm=openai.realtime.RealtimeModel(modalities=["text"]),
        # llm=google.realtime.RealtimeModel(
        #     model="gemini-2.5-flash-native-audio-preview-09-2025", modalities=["AUDIO"],
        # ),
        tts=google.TTS(
            voice_name=voice_name,
            language=language,
        ),
        vad=silero.VAD.load(),
        preemptive_generation=True,
    )
    logger.info("[Session] ✅ Created session with TTS and VAD")

    logger.info(f"[Session] 📝 Setting up conversation_item_added listener for room {room_name}")

    @session.on("conversation_item_added")
    def on_conversation_item_added(event: ConversationItemAddedEvent):
        try:
            role = event.item.role
            text = event.item.text_content or ""
            if not text:
                return

            if role == "user":
                speaker = "User"
            elif role == "assistant":
                speaker = "Acmevoice"
            else:
                return

            entry = {
                "speaker": speaker,
                "message": text,
                "timestamp": datetime.now().isoformat(),
            }

            logger.info(f"[Transcript] {room_name} {speaker}: {text[:80]}...")
            append_to_room_transcript(room_name, entry)

        except Exception as e:
            logger.error(f"[Transcript] ❌ Error in conversation_item_added: {e}", exc_info=True)

    assistant = Assistant(user_id=user_id, room_name=room_name)

    await session.start(
        room=ctx.room,
        agent=assistant,
        room_input_options=RoomInputOptions(
            noise_cancellation=noise_cancellation.BVCTelephony(),
        ),
    )
    logger.info("[Session] ✅ Agent session started")

    await background_audio.start(room=ctx.room, agent_session=session)
    logger.info("[Session] ✅ Background audio started")

    await session.say(greeting, allow_interruptions=True)
    logger.info(f"[Session] ✅ Greeting spoken: '{greeting[:50]}...'")

    try:
        append_to_room_transcript(room_name, {
            "speaker": "Acmevoice",
            "message": greeting,
            "timestamp": datetime.now().isoformat(),
        })
    except Exception as e:
        logger.error(f"[Transcript] ❌ Failed to log greeting: {e}")

    async def shutdown_hook(reason: str):
        logger.info(f"[Shutdown] 🔚 Session ending: {reason}")
        try:
            transcript = build_transcript_from_history(session)

            if not transcript:
                logger.warning("[Shutdown] ⚠️ No transcript items to save")
                return

            logger.info(f"[Shutdown] 💾 Saving {len(transcript)} transcript items for room {room_name}")

            session_id = str(uuid.uuid4())
            save_transcript(
                user_id,
                session_id,
                {
                    "session_id": session_id,
                    "timestamp": datetime.now().isoformat(),
                    "transcript": transcript,
                    },
                room_name=room_name,
                )


            # NOTE: analysis-on-shutdown is commented in your original
            # transcript_text = "\n".join(
            #     f"{t['speaker']}: {t['message']}" for t in transcript
            # )
            # analysis = await generate_analysis_from_transcript(transcript_text)
            # save_analysis(user_id, analysis)
            logger.info(f"[Shutdown] 🚀 Triggering background analysis for user {user_id}")
            executor.submit(run_analysis_background, user_id, room_name, transcript)
        
        except Exception as e:
            logger.error(f"[Shutdown] ❌ Error while saving transcript/analysis: {e}", exc_info=True)

    ctx.add_shutdown_callback(shutdown_hook)
    logger.info("[Session] ✅ Shutdown hook registered")
    logger.info("[Session] 🎯 Agent ready and listening...")

# ===================== MAIN =====================
if __name__ == "__main__":
    import threading
    import uvicorn

    logger.info("🚀 Starting FastAPI server...")

    def run_fastapi():
    # Use the app object directly so filename/module name doesn't matter
        uvicorn.run(
            app,
            host="0.0.0.0",
            port=int(os.getenv("FASTAPI_PORT", 8092)),
            reload=False,
            log_level="info",
        )


    fastapi_thread = threading.Thread(target=run_fastapi, daemon=True)
    fastapi_thread.start()

    logger.info("⏳ Waiting for FastAPI to start...")
    time.sleep(2)

    # ===== START CLEANUP THREAD HERE =====
    logger.info("🧹 Starting cleanup background job...")
    cleanup_thread = threading.Thread(target=cleanup_all_collections, daemon=True)
    cleanup_thread.start()
    logger.info("🧹 Cleanup thread started (runs every 2 hours)")

    logger.info("🚀 Starting LiveKit agent worker...")
    logger.info(f"   Connecting to: {LIVEKIT_URL}")

    cli.run_app(
        WorkerOptions(
            entrypoint_fnc=entrypoint
        )
    )
	

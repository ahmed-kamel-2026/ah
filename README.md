import io
import os
import re
import json
import math
import time
import asyncio
import socket
import subprocess
import hashlib
import threading
import queue
import textwrap
import urllib.request
from datetime import datetime
import tkinter as tk
import numpy as np
import soundfile as sf
import pygame
from pygame.locals import (
    DOUBLEBUF,
    OPENGL,
    RESIZABLE,
    VIDEORESIZE,
    QUIT,
    KEYDOWN,
    MOUSEBUTTONDOWN,
    MOUSEBUTTONUP,
    MOUSEMOTION,
    K_1,
    K_2,
    K_3,
    K_RETURN,
    K_BACKSPACE,
    K_DELETE,
    K_LEFT,
    K_RIGHT,
    K_HOME,
    K_END,
    K_TAB,
    K_F11,
    K_a,
    K_b,
    K_c,
    K_l,
    K_m,
    K_r,
    K_t,
    K_u,
    K_v,
    K_x,
    K_z,
    KMOD_CTRL,
    KMOD_SHIFT,
)
from OpenGL.GL import *
from OpenGL.GLU import *
from google import genai
from google.genai import types
from kokoro_onnx import Kokoro

try:
    from pypdf import PdfReader
except ImportError:
    PdfReader = None

try:
    import psycopg
    from pgvector.psycopg import register_vector
except ImportError:
    psycopg = None
    register_vector = None

try:
    from ddgs import DDGS
except ImportError:
    DDGS = None

try:
    import arabic_reshaper
    from bidi.algorithm import get_display as bidi_get_display
except ImportError:
    arabic_reshaper = None
    bidi_get_display = None

try:
    import edge_tts
except ImportError:
    edge_tts = None


# ==========================================
# 0. WINDOWS CLIPBOARD, WINDOW STATE & ARABIC RTL SHAPING
# ==========================================
def get_clipboard_text() -> str:
    try:
        root = tk.Tk()
        root.withdraw()
        text = root.clipboard_get()
        root.destroy()
        return str(text)
    except Exception:
        return ""


def set_clipboard_text(text: str):
    if not text:
        return
    try:
        root = tk.Tk()
        root.withdraw()
        root.clipboard_clear()
        root.clipboard_append(text)
        root.update()
        root.destroy()
    except Exception:
        pass


ARABIC_CHAR_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]")


def contains_arabic(text: str) -> bool:
    return bool(ARABIC_CHAR_RE.search(text))


def shape_display_text(text: str) -> str:
    """Reshapes Arabic ligatures and applies BiDi RTL ordering for Pygame OpenGL rendering."""
    if not text or not contains_arabic(text):
        return text
    if arabic_reshaper is not None and bidi_get_display is not None:
        try:
            reshaped = arabic_reshaper.reshape(text)
            return bidi_get_display(reshaped)
        except Exception:
            pass
    return text


def toggle_window_maximize(is_currently_max: bool, windowed_size: tuple[int, int]) -> tuple[bool, tuple[int, int]]:
    """Maximizes or restores the SDL2/Pygame window cleanly on Windows."""
    try:
        from pygame._sdl2.video import Window
        win = Window.from_display_module()
        if not is_currently_max:
            win.maximize()
            return True, win.size
        else:
            win.restore()
            win.size = windowed_size
            return False, windowed_size
    except Exception:
        info = pygame.display.Info()
        if not is_currently_max:
            new_size = (max(980, info.current_w - 40), max(680, info.current_h - 80))
            pygame.display.set_mode(new_size, DOUBLEBUF | OPENGL | RESIZABLE, vsync=1)
            return True, new_size
        else:
            pygame.display.set_mode(windowed_size, DOUBLEBUF | OPENGL | RESIZABLE, vsync=1)
            return False, windowed_size


# ==========================================
# 1. PERSISTENT LOCAL MEMORY & PORTABLE PGVECTOR CONFIG
# ==========================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MEMORY_PATH = os.path.join(BASE_DIR, "emma_memory.json")
KNOWLEDGE_DIR = os.path.join(BASE_DIR, "knowledge")
RAG_INDEX_PATH = os.path.join(BASE_DIR, "emma_rag_index.json")

PORTABLE_PG_DIR = os.path.join(os.path.expanduser("~"), "pg17")
PG_DSN = os.environ.get("EMMA_PG_DSN", "postgresql://postgres:postgres@localhost:5432/emma_rag")
EMBED_DIM = 768

MAX_HISTORY_TURNS = 16
MAX_STORED_FACTS = 25

memory_lock = threading.Lock()
rag_lock = threading.Lock()
pg_start_lock = threading.Lock()


def is_pg_listening(host: str = "127.0.0.1", port: int = 5432) -> bool:
    try:
        with socket.create_connection((host, port), timeout=0.3):
            return True
    except OSError:
        return False


def ensure_portable_postgres() -> bool:
    if is_pg_listening():
        return True

    with pg_start_lock:
        if is_pg_listening():
            return True

        pg_ctl = os.path.join(PORTABLE_PG_DIR, "bin", "pg_ctl.exe")
        data_dir = os.path.join(PORTABLE_PG_DIR, "data")
        log_file = os.path.join(PORTABLE_PG_DIR, "postgres.log")

        if not (os.path.isfile(pg_ctl) and os.path.isdir(data_dir)):
            return False

        pid_file = os.path.join(data_dir, "postmaster.pid")
        if os.path.exists(pid_file) and not is_pg_listening():
            try:
                os.remove(pid_file)
            except OSError:
                pass

        print(f"[PGVector Auto-Start]: Launching portable PostgreSQL in {PORTABLE_PG_DIR}...")
        try:
            creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            subprocess.Popen(
                [pg_ctl, "-D", data_dir, "-l", log_file, "start"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=creation_flags,
            )
            for _ in range(40):
                if is_pg_listening():
                    print("[PGVector Auto-Start]: Server listening on localhost:5432")
                    return True
                time.sleep(0.2)
        except Exception as e:
            print(f"[PGVector Auto-Start Warning]: {e}")
        return is_pg_listening()


def load_memory() -> dict:
    if os.path.exists(MEMORY_PATH):
        try:
            with open(MEMORY_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, dict):
                    data.setdefault("facts", [])
                    data.setdefault("history", [])
                    return data
        except Exception as e:
            print(f"[Memory Load Warning]: {e}")
    return {"facts": [], "history": []}


def save_memory(mem: dict):
    with memory_lock:
        tmp_path = MEMORY_PATH + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(mem, f, indent=2, ensure_ascii=False)
        os.replace(tmp_path, MEMORY_PATH)


memory_store = load_memory()
print(f"[Memory Loaded]: {len(memory_store['facts'])} saved facts, {len(memory_store['history'])} recent messages")


# ==========================================
# 2. VISUAL THEMES, AVATAR SHAPES, ARABIC SWITCH & MUTE STATE
# ==========================================
BG_WATERMARK_TEXT = "Hand-in-Sand"

BG_THEMES = [
    {
        "name": "Midnight",
        "bg": (0.05, 0.06, 0.09),
        "hud_bg": (0.10, 0.13, 0.19, 0.88),
        "pill_bg": (0.12, 0.17, 0.25, 0.88),
        "pill_active": (0.20, 0.48, 0.68, 0.95),
        "sel_bg": (0.22, 0.55, 0.82, 0.55),
        "border": (0.30, 0.80, 1.0, 0.90),
        "sub_text": (155, 232, 255),
        "meta_text": (135, 220, 245),
        "watermark": (110, 185, 235),
    },
    {
        "name": "Obsidian",
        "bg": (0.03, 0.03, 0.04),
        "hud_bg": (0.09, 0.09, 0.11, 0.90),
        "pill_bg": (0.13, 0.13, 0.16, 0.90),
        "pill_active": (0.48, 0.40, 0.16, 0.95),
        "sel_bg": (0.65, 0.52, 0.18, 0.55),
        "border": (0.85, 0.72, 0.32, 0.90),
        "sub_text": (245, 236, 205),
        "meta_text": (225, 200, 130),
        "watermark": (215, 185, 105),
    },
    {
        "name": "Emerald",
        "bg": (0.03, 0.08, 0.06),
        "hud_bg": (0.06, 0.15, 0.12, 0.88),
        "pill_bg": (0.08, 0.20, 0.16, 0.88),
        "pill_active": (0.14, 0.52, 0.36, 0.95),
        "sel_bg": (0.18, 0.65, 0.45, 0.55),
        "border": (0.25, 0.92, 0.62, 0.90),
        "sub_text": (175, 250, 215),
        "meta_text": (135, 235, 190),
        "watermark": (95, 225, 165),
    },
    {
        "name": "Sunset",
        "bg": (0.09, 0.04, 0.08),
        "hud_bg": (0.17, 0.08, 0.15, 0.88),
        "pill_bg": (0.22, 0.11, 0.19, 0.88),
        "pill_active": (0.58, 0.24, 0.42, 0.95),
        "sel_bg": (0.72, 0.30, 0.52, 0.55),
        "border": (1.00, 0.52, 0.72, 0.90),
        "sub_text": (255, 210, 230),
        "meta_text": (245, 175, 208),
        "watermark": (240, 145, 190),
    },
]
bg_theme_idx = 0

AVATAR_SHAPES = ["Sphere", "Icosahedron", "Torus", "DNA Helix"]
avatar_shape_idx = 0
voice_muted = False
arabic_mode_enabled = False


def toggle_arabic_mode() -> str:
    global arabic_mode_enabled
    arabic_mode_enabled = not arabic_mode_enabled
    if arabic_mode_enabled:
        print("[Language Switch]: ARABIC ON (Replies & Voice locked to Arabic)")
        return "تم تفعيل وضع اللغة العربية. سأتحدث وأجيب بالعربية الآن."
    else:
        print("[Language Switch]: ARABIC OFF (English / Auto)")
        return "Arabic mode turned OFF. Switched back to English."


# ==========================================
# 3. THREE MUTUALLY EXCLUSIVE OPERATION MODES
# ==========================================
OP_MODES = ["emma", "rag", "web"]
OP_MODE_LABELS = {
    "emma": "1:EMMA (Own Brain)",
    "rag": "2:RAG (PGVector Docs)",
    "web": "3:WEB (Live Search)",
}
op_mode_idx = 0


def set_operation_mode(new_idx: int) -> str:
    global op_mode_idx
    op_mode_idx = new_idx % len(OP_MODES)
    mode_key = OP_MODES[op_mode_idx]
    if mode_key == "emma":
        msg = "Mode 1 active: Emma's own brain only. RAG and Live Web are disabled."
    elif mode_key == "rag":
        msg = f"Mode 2 active: RAG only ({rag_status_text}). Outside guessing and Live Web are disabled."
    else:
        msg = "Mode 3 active: Live Web search only. Local RAG is disabled."
    print(f"[Operation Mode]: {OP_MODE_LABELS[mode_key]}")
    return msg


# ==========================================
# 4. HYBRID AI ENGINE (DYNAMIC DISCOVERY + OLLAMA FAILOVER)
# ==========================================
def init_gemini_client():
    api_key = (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()
    if not api_key:
        print("[Cloud Engine Notice]: GEMINI_API_KEY not found -> running in LOCAL Ollama engine.")
        return None
    try:
        return genai.Client(api_key=api_key, http_options=types.HttpOptions(api_version="v1beta"))
    except Exception as e:
        print(f"[Cloud Engine Notice]: Cloud init skipped ({e}) -> using LOCAL Ollama engine.")
        return None


client = init_gemini_client()

PREFERRED_CLOUD_MODELS = [
    "gemini-3.1-flash-lite",
    "gemini-3-flash-preview",
    "gemini-3.1-pro-preview",
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
]

EMBEDDING_CANDIDATES = [
    "gemini-embedding-001",
    "text-embedding-004",
]

OLLAMA_URL = "http://127.0.0.1:11434"
cloud_cooldown_until = 0.0 if client is not None else float("inf")
google_search_supported = True
CPU_THREADS = max(2, (os.cpu_count() or 4) - 2)


def discover_cloud_models() -> tuple[list[str], str]:
    if client is None:
        return [], EMBEDDING_CANDIDATES[0]
    available_gen: set[str] = set()
    available_emb: set[str] = set()
    try:
        for m in client.models.list():
            name = m.name.replace("models/", "")
            actions = getattr(m, "supported_actions", []) or []
            if "generateContent" in actions:
                available_gen.add(name)
            if "embedContent" in actions or "embedding" in name:
                available_emb.add(name)
    except Exception as e:
        print(f"[Model Discovery Warning]: {e}")

    ordered_gen = [m for m in PREFERRED_CLOUD_MODELS if m in available_gen]
    if not ordered_gen:
        flash_models = sorted(
            [
                m
                for m in available_gen
                if "flash" in m and "tts" not in m and "image" not in m and "audio" not in m and "lite-preview" not in m
            ],
            reverse=True,
        )
        ordered_gen = flash_models[:3] if flash_models else ["gemini-3.1-flash-lite", "gemini-3-flash-preview"]

    emb_model = next((e for e in EMBEDDING_CANDIDATES if e in available_emb), EMBEDDING_CANDIDATES[0])
    return ordered_gen, emb_model


def discover_ollama_model() -> str | None:
    try:
        req = urllib.request.Request(f"{OLLAMA_URL}/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=0.8) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            models = [m.get("name") for m in data.get("models", []) if m.get("name")]
            if models:
                for pref in ("qwen2.5:1.5b", "llama3.2:3b", "llama3.2:1b", "qwen2.5", "llama3.2", "gemma", "mistral"):
                    for m in models:
                        if pref in m.lower():
                            return m
                return models[0]
    except Exception:
        pass
    return None


def warm_up_ollama(model_name: str | None):
    if not model_name:
        return
    try:
        payload = json.dumps(
            {
                "model": model_name,
                "messages": [{"role": "user", "content": "hi"}],
                "stream": False,
                "keep_alive": -1,
                "options": {"num_predict": 1, "num_ctx": 1536, "num_thread": CPU_THREADS},
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{OLLAMA_URL}/api/chat",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            resp.read()
        print(f"[Local Engine Warmed]: {model_name}")
    except Exception:
        pass


CLOUD_MODELS, EMBEDDING_MODEL = discover_cloud_models()
LOCAL_OLLAMA_MODEL = discover_ollama_model()
ACTIVE_MODEL = CLOUD_MODELS[0] if CLOUD_MODELS else "Disabled"

if client is not None and LOCAL_OLLAMA_MODEL:
    ENGINE_MODES = ["hybrid", "local", "cloud"]
elif client is not None:
    ENGINE_MODES = ["cloud"]
else:
    ENGINE_MODES = ["local"]

engine_mode_idx = 0

print(
    f"[Engine Ready]: Compute={ENGINE_MODES[engine_mode_idx].upper()} | "
    f"Cloud={CLOUD_MODELS if client else 'Offline'} | Local={LOCAL_OLLAMA_MODEL or 'None'}"
)


# ==========================================
# 5. POSTGRESQL + PGVECTOR HYBRID RAG ENGINE
# ==========================================
SUPPORTED_EXTS = {".txt", ".md", ".pdf", ".py", ".csv", ".json", ".log"}
CHUNKER_VERSION = "v4_pgvector_hybrid"
rag_chunks: list[dict] = []
rag_status_text = "Initializing..."
rag_indexing_in_progress = False
pg_available = False

last_rag_context = ""
last_rag_topic = ""

RAG_FOLLOWUP_RE = re.compile(
    r"\b(from (the )?rag|using (the )?rag|exact answer|from (the )?(doc|file|snippet|context|knowledge)|what did it say|more details|elaborate)\b",
    re.IGNORECASE,
)

LIST_DOCS_RE = re.compile(
    r"\b(what is in my knowledge|what files|which files|list (my )?(files|docs|documents)|what documents)\b",
    re.IGNORECASE,
)


def get_pg_connection():
    if psycopg is None or register_vector is None:
        return None
    if not ensure_portable_postgres():
        return None
    try:
        conn = psycopg.connect(PG_DSN, connect_timeout=4)
        with conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
        conn.commit()
        register_vector(conn)
        return conn
    except Exception as e:
        print(f"[PGVector Notice]: Falling back to local JSON index ({e})")
        return None


def init_pgvector_schema(conn, force_clean: bool = False):
    with conn.cursor() as cur:
        if force_clean:
            cur.execute("DROP TABLE IF EXISTS emma_chunks;")

        cur.execute(
            f"""
            CREATE TABLE IF NOT EXISTS emma_chunks (
                id SERIAL PRIMARY KEY,
                source TEXT NOT NULL,
                file_hash TEXT NOT NULL,
                chunk_index INT NOT NULL,
                content TEXT NOT NULL,
                embedding vector({EMBED_DIM})
            );
            """
        )
        cur.execute("CREATE INDEX IF NOT EXISTS idx_emma_chunks_source ON emma_chunks (source);")
        cur.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_emma_chunks_fts
            ON emma_chunks USING GIN (to_tsvector('english', content));
            """
        )
        cur.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_emma_chunks_hnsw
            ON emma_chunks USING hnsw (embedding vector_cosine_ops);
            """
        )
    conn.commit()


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def extract_file_text(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        if PdfReader is None:
            print(f"[RAG Warning]: Install pypdf (`py -m pip install pypdf`) to read {os.path.basename(path)}")
            return ""
        reader = PdfReader(path)
        pages = []
        for idx, page in enumerate(reader.pages, start=1):
            page_txt = (page.extract_text() or "").strip()
            if page_txt:
                pages.append(f"[Page {idx}]\n{page_txt}")
        return "\n\n".join(pages)
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def structure_aware_chunk(text: str, target_size: int = 1100, overlap: int = 200) -> list[str]:
    normalized = text.replace("\r\n", "\n").strip()
    if not normalized:
        return []

    blocks = re.split(r"\n\s*\n|(?=\n#{1,4}\s)|(?=\[Page \d+\])", normalized)
    blocks = [re.sub(r"[ \t]+", " ", b).strip() for b in blocks if b and b.strip()]

    chunks: list[str] = []
    current = ""

    for block in blocks:
        if len(block) > target_size:
            if current:
                chunks.append(current.strip())
                current = ""
            sentences = re.split(r"(?<=[.!?])\s+|\n", block)
            sub = ""
            for sent in sentences:
                sent = sent.strip()
                if not sent:
                    continue
                if len(sub) + len(sent) + 1 <= target_size:
                    sub = f"{sub} {sent}".strip()
                else:
                    if sub:
                        chunks.append(sub)
                    sub = sent[:target_size]
            if sub:
                current = sub
            continue

        if len(current) + len(block) + 2 <= target_size:
            current = f"{current}\n\n{block}".strip()
        else:
            if current:
                chunks.append(current.strip())
                tail = current[-overlap:].strip()
                current = f"{tail}\n\n{block}".strip() if tail else block
            else:
                current = block

    if current.strip():
        chunks.append(current.strip())

    return [c for c in chunks if len(c) >= 35]


def embed_texts(texts: list[str]) -> list[list[float] | None]:
    if not texts:
        return []
    if client is None or time.time() < cloud_cooldown_until:
        return [None] * len(texts)

    vectors: list[list[float] | None] = []
    batch_size = 32
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        try:
            resp = client.models.embed_content(
                model=EMBEDDING_MODEL,
                contents=batch,
                config=types.EmbedContentConfig(output_dimensionality=EMBED_DIM),
            )
            for emb in resp.embeddings:
                vec = np.array(emb.values, dtype=np.float32)
                norm = np.linalg.norm(vec)
                if norm > 0:
                    vec = vec / norm
                vectors.append(vec.tolist())
        except Exception:
            vectors.extend([None] * len(batch))
    return vectors


def rebuild_rag_index_json(force_clean: bool = False):
    global rag_chunks, rag_status_text
    if force_clean and os.path.exists(RAG_INDEX_PATH):
        os.remove(RAG_INDEX_PATH)

    cached_files: dict[str, dict] = {}
    if not force_clean and os.path.exists(RAG_INDEX_PATH):
        try:
            with open(RAG_INDEX_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
                if (
                    data.get("embedding_model") == EMBEDDING_MODEL
                    and data.get("chunker_version") == CHUNKER_VERSION
                ):
                    cached_files = data.get("files", {})
        except Exception:
            cached_files = {}

    updated_files: dict[str, dict] = {}
    all_chunks: list[dict] = []

    for root, _, filenames in os.walk(KNOWLEDGE_DIR):
        for fname in sorted(filenames):
            ext = os.path.splitext(fname)[1].lower()
            if ext not in SUPPORTED_EXTS:
                continue
            full_path = os.path.join(root, fname)
            rel_name = os.path.relpath(full_path, KNOWLEDGE_DIR)
            fhash = file_sha256(full_path)

            if rel_name in cached_files and cached_files[rel_name].get("sha256") == fhash:
                entry = cached_files[rel_name]
            else:
                print(f"[RAG Indexing (JSON)]: {rel_name}...")
                raw_text = extract_file_text(full_path)
                pieces = structure_aware_chunk(raw_text)
                vecs = embed_texts(pieces)
                entry = {
                    "sha256": fhash,
                    "chunks": [
                        {"source": rel_name, "text": p, "vec": v}
                        for p, v in zip(pieces, vecs)
                    ],
                }

            updated_files[rel_name] = entry
            all_chunks.extend(entry["chunks"])

    tmp_idx = RAG_INDEX_PATH + ".tmp"
    with open(tmp_idx, "w", encoding="utf-8") as f:
        json.dump(
            {
                "embedding_model": EMBEDDING_MODEL,
                "chunker_version": CHUNKER_VERSION,
                "files": updated_files,
            },
            f,
        )
    os.replace(tmp_idx, RAG_INDEX_PATH)

    with rag_lock:
        rag_chunks = all_chunks
        rag_status_text = f"JSON: {len(updated_files)} docs ({len(all_chunks)} chunks)"
    print(f"[RAG Ready]: {rag_status_text}")


def rebuild_rag_index(force_clean: bool = False):
    global rag_status_text, pg_available, last_rag_context, last_rag_topic, rag_indexing_in_progress
    rag_indexing_in_progress = True
    os.makedirs(KNOWLEDGE_DIR, exist_ok=True)
    last_rag_context = ""
    last_rag_topic = ""

    try:
        conn = get_pg_connection()
        if conn is None:
            pg_available = False
            rebuild_rag_index_json(force_clean=force_clean)
            return

        try:
            init_pgvector_schema(conn, force_clean=force_clean)
            pg_available = True

            existing_hashes: dict[str, str] = {}
            with conn.cursor() as cur:
                cur.execute("SELECT DISTINCT source, file_hash FROM emma_chunks;")
                for src, fhash in cur.fetchall():
                    existing_hashes[src] = fhash

            disk_files: dict[str, tuple[str, str]] = {}
            for root, _, filenames in os.walk(KNOWLEDGE_DIR):
                for fname in sorted(filenames):
                    ext = os.path.splitext(fname)[1].lower()
                    if ext not in SUPPORTED_EXTS:
                        continue
                    full_path = os.path.join(root, fname)
                    rel_name = os.path.relpath(full_path, KNOWLEDGE_DIR)
                    disk_files[rel_name] = (full_path, file_sha256(full_path))

            deleted_sources = set(existing_hashes.keys()) - set(disk_files.keys())
            if deleted_sources:
                with conn.cursor() as cur:
                    cur.execute("DELETE FROM emma_chunks WHERE source = ANY(%s);", (list(deleted_sources),))
                conn.commit()

            for rel_name, (full_path, fhash) in disk_files.items():
                if existing_hashes.get(rel_name) == fhash:
                    continue

                print(f"[PGVector Indexing]: {rel_name}...")
                raw_text = extract_file_text(full_path)
                pieces = structure_aware_chunk(raw_text)
                vecs = embed_texts(pieces)

                with conn.cursor() as cur:
                    cur.execute("DELETE FROM emma_chunks WHERE source = %s;", (rel_name,))
                    for idx, (piece, vec) in enumerate(zip(pieces, vecs)):
                        vec_arr = np.array(vec, dtype=np.float32) if vec is not None else None
                        cur.execute(
                            """
                            INSERT INTO emma_chunks (source, file_hash, chunk_index, content, embedding)
                            VALUES (%s, %s, %s, %s, %s);
                            """,
                            (rel_name, fhash, idx, piece, vec_arr),
                        )
                conn.commit()

            with conn.cursor() as cur:
                cur.execute("SELECT COUNT(DISTINCT source), COUNT(*) FROM emma_chunks;")
                doc_cnt, chunk_cnt = cur.fetchone()

            with rag_lock:
                rag_status_text = f"PGVector: {doc_cnt} docs ({chunk_cnt} chunks)"
            print(f"[RAG Ready]: {rag_status_text}")
        except Exception as e:
            print(f"[PGVector Index Error -> Switching to JSON]: {e}")
            pg_available = False
            rebuild_rag_index_json(force_clean=force_clean)
        finally:
            conn.close()
    finally:
        rag_indexing_in_progress = False


def retrieve_rag_context_json(cleaned_q: str, top_k: int = 4) -> str:
    global last_rag_context, last_rag_topic
    with rag_lock:
        snapshot = list(rag_chunks)
    if not snapshot:
        return ""

    if LIST_DOCS_RE.search(cleaned_q):
        sources = sorted({c["source"] for c in snapshot})
        return f"[Indexed Files]: {', '.join(sources)}\n\n[Sample Excerpt from {snapshot[0]['source']}]:\n{snapshot[0]['text']}"

    eng_mode = ENGINE_MODES[engine_mode_idx]
    q_vec = None
    if client is not None and eng_mode != "local" and time.time() >= cloud_cooldown_until:
        query_vecs = embed_texts([cleaned_q])
        if query_vecs and query_vecs[0] is not None:
            q_vec = np.array(query_vecs[0], dtype=np.float32)

    q_words = set(re.findall(r"\w{2,}", cleaned_q.lower())) - {
        "what", "from", "rag", "the", "and", "for", "with", "how", "why", "this", "that", "is", "are"
    }

    scored: list[tuple[float, dict]] = []
    for item in snapshot:
        sem_score = 0.0
        lex_score = 0.0

        c_words = set(re.findall(r"\w{2,}", item["text"].lower()))
        if q_words and c_words:
            overlap_cnt = len(q_words & c_words)
            lex_score = overlap_cnt / math.sqrt(len(q_words) * len(c_words))

        if q_vec is not None and item.get("vec") is not None:
            c_vec = np.array(item["vec"], dtype=np.float32)
            if c_vec.shape == q_vec.shape:
                sem_score = float(np.dot(q_vec, c_vec))
            combined = 0.75 * sem_score + 0.25 * lex_score
            threshold = 0.28
        else:
            combined = lex_score
            threshold = 0.08

        if combined >= threshold:
            scored.append((combined, item))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    top_hits = scored[:top_k]
    if not top_hits:
        return ""

    passages = [f"}}]\n{hit['text']}" for _, hit in top_hits]
    result = "\n\n---\n\n".join(passages)
    last_rag_context = result
    last_rag_topic = cleaned_q
    print(f"[RAG (JSON) Retrieved {len(top_hits)} chunks from]: {', '.join(h['source'] for _, h in top_hits)}")
    return result


def retrieve_rag_context(query: str, top_k: int = 4) -> str:
    global last_rag_context, last_rag_topic
    cleaned_q = query.strip()
    if not cleaned_q:
        return ""

    wait_cycles = 0
    while rag_indexing_in_progress and wait_cycles < 25:
        time.sleep(0.2)
        wait_cycles += 1

    if RAG_FOLLOWUP_RE.search(cleaned_q) and last_rag_context:
        print(f"[PGVector Reusing Cached Context for Topic]: {last_rag_topic}")
        return last_rag_context

    conn = get_pg_connection()
    if conn is None:
        return retrieve_rag_context_json(cleaned_q, top_k=top_k)

    try:
        with conn.cursor() as cur:
            if LIST_DOCS_RE.search(cleaned_q):
                cur.execute("SELECT source, COUNT(*) FROM emma_chunks GROUP BY source ORDER BY source;")
                doc_rows = cur.fetchall()
                if not doc_rows:
                    return ""
                summary_lines = [f"- {src} ({cnt} chunks)" for src, cnt in doc_rows]
                cur.execute("SELECT source, content FROM emma_chunks WHERE chunk_index = 0 LIMIT 4;")
                previews = [f"\n{cnt[:450]}" for src, cnt in cur.fetchall()]
                return "Indexed Knowledge Files:\n" + "\n".join(summary_lines) + "\n\n" + "\n\n---\n\n".join(previews)

        eng_mode = ENGINE_MODES[engine_mode_idx]
        q_vec = None
        if client is not None and eng_mode != "local" and time.time() >= cloud_cooldown_until:
            query_vecs = embed_texts([cleaned_q])
            if query_vecs and query_vecs[0] is not None:
                q_vec = np.array(query_vecs[0], dtype=np.float32)

        rows = []
        with conn.cursor() as cur:
            if q_vec is not None:
                cur.execute(
                    """
                    SELECT source, content,
                           (1 - (embedding <=> %s)) AS vec_sim,
                           (0.75 * (1 - (embedding <=> %s)) +
                            0.25 * LEAST(1.0, ts_rank_cd(to_tsvector('english', content), plainto_tsquery('english', %s)))) AS score
                    FROM emma_chunks
                    WHERE embedding IS NOT NULL
                    ORDER BY score DESC
                    LIMIT %s;
                    """,
                    (q_vec, q_vec, cleaned_q, top_k),
                )
                rows = [
                    (src, content, score)
                    for src, content, vec_sim, score in cur.fetchall()
                    if vec_sim >= 0.28 and score >= 0.28
                ]

            if not rows:
                cur.execute(
                    """
                    SELECT source, content,
                           ts_rank_cd(to_tsvector('english', content), websearch_to_tsquery('english', %s)) AS score
                    FROM emma_chunks
                    WHERE to_tsvector('english', content) @@ websearch_to_tsquery('english', %s)
                    ORDER BY score DESC
                    LIMIT %s;
                    """,
                    (cleaned_q, cleaned_q, top_k),
                )
                rows = [(src, content, score) for src, content, score in cur.fetchall() if score > 0.001]

            if not rows:
                keywords = [
                    w
                    for w in re.findall(r"[A-Za-z0-9_\u0600-\u06FF]{2,}", cleaned_q)
                    if w.lower() not in {"what", "is", "are", "the", "how", "does", "for", "and", "with", "explain", "define"}
                ]
                if keywords:
                    kw = max(keywords, key=len)
                    cur.execute(
                        """
                        SELECT source, content, 0.5 AS score
                        FROM emma_chunks
                        WHERE content ILIKE %s
                        ORDER BY chunk_index ASC
                        LIMIT %s;
                        """,
                        (f"%{kw}%", top_k),
                    )
                    rows = cur.fetchall()

        if not rows:
            return ""

        passages = [f"\n{content}" for src, content, _ in rows]
        result = "\n\n---\n\n".join(passages)
        last_rag_context = result
        last_rag_topic = cleaned_q
        print(f"[PGVector Retrieved {len(rows)} chunks from]: {', '.join(src for src, _, _ in rows)}")
        return result
    except Exception as e:
        print(f"[PGVector Query Error]: {e}")
        return retrieve_rag_context_json(cleaned_q, top_k=top_k)
    finally:
        conn.close()


# ==========================================
# 6. LIVE WEB SEARCH HELPER (FOR MODE 3: WEB ONLY)
# ==========================================
def fetch_ddgs_web_context(query: str, max_results: int = 4) -> str:
    if DDGS is None:
        return ""
    try:
        hits = list(DDGS().text(query, max_results=max_results))
        if not hits:
            return ""
        snippets = [
            f"[Web Source: {h.get('title', 'Result')}]\n{h.get('body', '')}"
            for h in hits
            if h.get("body")
        ]
        if snippets:
            print(f"[Live Web (DDGS)]: Retrieved {len(snippets)} results")
        return "\n\n---\n\n".join(snippets)
    except Exception as e:
        print(f"[Live Web (DDGS) Warning]: {e}")
        return ""


# ==========================================
# 7. STRICT MODE-ISOLATED SYSTEM PROMPTS & CHAT BUILDERS
# ==========================================
def build_system_prompt(op_mode: str) -> str:
    now_local = datetime.now().astimezone()
    tz_name = now_local.tzname() or "Local Time"
    live_clock = now_local.strftime(f"%A, %B %d, %Y at %I:%M %p ({tz_name})")

    if arabic_mode_enabled:
        lang_instruction = (
            "LANGUAGE OVERRIDE (ARABIC MODE IS ON): You MUST write your ENTIRE response in clear, natural Arabic "
            "(Egyptian Arabic or Modern Standard Arabic), even if the user writes in English or asks about English technical terms "
            "(keep standard IC acronyms like LOD, WPE, or OSE clear while explaining in Arabic). "
        )
    else:
        lang_instruction = (
            "Reply in the same language the user writes in (English by default, or Arabic if the user writes in Arabic). "
        )

    common_voice_rules = (
        "Your name is Emma (the assistant); never address the user as Emma. "
        + lang_instruction
        + f"Current local date and time: {live_clock}. Always rely on this exact clock for the current date, day, or time. "
        "Keep answers concise, complete, and natural: 2 to 4 clear spoken sentences, always finishing your last sentence. "
        "Never use markdown, bullet points, or emojis."
    )

    if op_mode == "rag":
        return (
            "You are Emma operating in STRICT KNOWLEDGE-BASE RAG MODE. "
            "Answer ONLY using facts explicitly stated in the provided local document snippets, and mention the source filename briefly when helpful. "
            "Do NOT use outside knowledge, internet guesses, or assumptions. "
            "If the provided snippets do not contain the answer, say clearly that it was not found in their knowledge files. "
            + common_voice_rules
        )

    if op_mode == "web":
        return (
            "You are Emma operating in STRICT LIVE WEB SEARCH MODE. "
            "Answer using the live web search grounding or provided live web snippets to give accurate, up-to-date facts. "
            "Do NOT rely on stale training dates or local documents. "
            + common_voice_rules
        )

    prompt = (
        "You are Emma, a sharp, warm, witty, and chill conversational AI assistant chatting using your own built-in knowledge and memory. "
        + common_voice_rules
    )
    if memory_store["facts"]:
        facts_block = "\n".join(f"- {fact}" for fact in memory_store["facts"])
        prompt += f"\n\nRemembered user context:\n{facts_block}"
    return prompt


def build_genai_history() -> list[types.Content]:
    contents = []
    for entry in memory_store["history"][-MAX_HISTORY_TURNS:]:
        role = entry.get("role")
        text = entry.get("text", "").strip()
        if role in ("user", "model") and text:
            contents.append(types.Content(role=role, parts=[types.Part.from_text(text=text)]))
    return contents


def create_chat(model_name: str, op_mode: str, use_google_search_tool: bool = False):
    temperature = 0.15 if op_mode == "rag" else (0.3 if op_mode == "web" else 0.7)
    cfg_kwargs = dict(
        system_instruction=build_system_prompt(op_mode),
        temperature=temperature,
        max_output_tokens=450,
    )
    if "gemini-3" in model_name:
        cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_level="MINIMAL")
    elif "2.5" in model_name:
        cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)

    if use_google_search_tool:
        cfg_kwargs["tools"] = [types.Tool(google_search=types.GoogleSearch())]

    history = [] if op_mode == "rag" else build_genai_history()

    return client.chats.create(
        model=model_name,
        history=history,
        config=types.GenerateContentConfig(**cfg_kwargs),
    )


def query_local_ollama(user_prompt: str, op_mode: str) -> str | None:
    global emma_subtitle, LOCAL_OLLAMA_MODEL
    if not LOCAL_OLLAMA_MODEL:
        LOCAL_OLLAMA_MODEL = discover_ollama_model()
    if not LOCAL_OLLAMA_MODEL:
        return None

    messages = [{"role": "system", "content": build_system_prompt(op_mode)}]
    if op_mode != "rag":
        for entry in memory_store["history"][-8:]:
            role = "assistant" if entry.get("role") == "model" else "user"
            txt = entry.get("text", "").strip()
            if txt:
                messages.append({"role": role, "content": txt})
    messages.append({"role": "user", "content": user_prompt})

    temperature = 0.15 if op_mode == "rag" else 0.65
    payload = json.dumps(
        {
            "model": LOCAL_OLLAMA_MODEL,
            "messages": messages,
            "stream": True,
            "keep_alive": -1,
            "options": {
                "temperature": temperature,
                "num_predict": 140,
                "num_ctx": 1536,
                "num_thread": CPU_THREADS,
            },
        }
    ).encode("utf-8")

    try:
        req = urllib.request.Request(
            f"{OLLAMA_URL}/api/chat",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        full_reply = ""
        with urllib.request.urlopen(req, timeout=30) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="ignore").strip()
                if not line:
                    continue
                chunk = json.loads(line)
                token = chunk.get("message", {}).get("content", "")
                if token:
                    full_reply += token
                    emma_subtitle = full_reply.strip()
                if chunk.get("done"):
                    break
        return full_reply.strip() or None
    except Exception as e:
        print(f"[Local Ollama Error]: {e}")
        return None


def extract_and_store_facts(user_text: str, assistant_reply: str):
    if client is None or not CLOUD_MODELS or time.time() < cloud_cooldown_until:
        return
    existing = "\n".join(f"- {f}" for f in memory_store["facts"]) or "None yet"
    extractor_prompt = (
        "Extract any new, durable personal facts, preferences, names, skills, or ongoing projects "
        "revealed by the user in this exchange. Ignore small talk.\n"
        f"Already known facts:\n{existing}\n\n"
        f"User said: {user_text}\n"
        f"Emma replied: {assistant_reply}\n\n"
        "Return ONLY a JSON array of short factual strings, or [] if none."
    )
    try:
        resp = client.models.generate_content(
            model=CLOUD_MODELS[0],
            contents=extractor_prompt,
            config=types.GenerateContentConfig(
                temperature=0.1,
                max_output_tokens=150,
                response_mime_type="application/json",
            ),
        )
        new_facts = json.loads((resp.text or "[]").strip())
        if isinstance(new_facts, list) and new_facts:
            added = False
            for item in new_facts:
                fact_str = str(item).strip()
                if fact_str and fact_str not in memory_store["facts"]:
                    memory_store["facts"].append(fact_str)
                    added = True
            if added:
                memory_store["facts"] = memory_store["facts"][-MAX_STORED_FACTS:]
                save_memory(memory_store)
    except Exception:
        pass


def record_turn(user_text: str, assistant_reply: str, op_mode: str):
    now = datetime.now().isoformat(timespec="seconds")
    memory_store["history"].append({"role": "user", "text": user_text, "ts": now})
    memory_store["history"].append({"role": "model", "text": assistant_reply, "ts": now})
    memory_store["history"] = memory_store["history"][-(MAX_HISTORY_TURNS * 2):]
    save_memory(memory_store)
    if op_mode == "emma" and client is not None and ENGINE_MODES[engine_mode_idx] != "local":
        threading.Thread(target=extract_and_store_facts, args=(user_text, assistant_reply), daemon=True).start()


current_amplitude = 0.0
is_thinking = False
emma_subtitle = "Loading Emma's neural voice & PGVector RAG..."
last_emma_reply = ""
speech_queue: queue.Queue[tuple[str, str | None] | None] = queue.Queue()

ACCENT_PRESETS = ["us", "uk"]
current_english_accent_idx = 0


# ==========================================
# 8. MULTILINGUAL NEURAL VOICE ENGINE (KOKORO + ARABIC EDGE-TTS)
# ==========================================
MODEL_PATH = os.path.join(BASE_DIR, "kokoro-v1.0.onnx")
VOICES_PATH = os.path.join(BASE_DIR, "voices-v1.0.bin")
ARABIC_VOICE_ID = "ar-EG-SalmaNeural"


def detect_speech_profile(text: str, user_prompt: str, default_en: str) -> str:
    if arabic_mode_enabled or contains_arabic(text):
        return "ar"

    prompt_lower = user_prompt.lower()
    text_lower = f" {text.lower()} "

    if any(k in prompt_lower for k in ["british", "uk accent", "english accent", "london"]):
        return "uk"
    if any(k in prompt_lower for k in ["american", "us accent"]):
        return "us"

    if any(ch in text_lower for ch in ["¿", "¡", "ñ"]) or sum(
        w in text_lower for w in [" hola ", " cómo ", " qué ", " por ", " para ", " gracias ", " claro ", " puedo ", " estoy "]
    ) >= 2:
        return "es"

    if any(ch in text_lower for ch in ["ç", "œ", "ê", "è", "à", "ù"]) or sum(
        w in text_lower for w in [" bonjour ", " merci ", " je ", " suis ", " avec ", " pour ", " comment ", " bien "]
    ) >= 2:
        return "fr"

    if sum(
        w in text_lower for w in [" ciao ", " grazie ", " come ", " sono ", " molto ", " posso ", " bene ", " tutto "]
    ) >= 2:
        return "it"

    if any(ch in text_lower for ch in ["ã", "õ"]) or sum(
        w in text_lower for w in [" olá ", " obrigado ", " obrigada ", " você ", " tudo ", " como ", " posso "]
    ) >= 2:
        return "pt"

    return default_en


def synthesize_arabic_audio(clean_text: str) -> bytes | None:
    if edge_tts is None:
        return None

    async def _run() -> bytes:
        communicate = edge_tts.Communicate(clean_text, voice=ARABIC_VOICE_ID, rate="+5%")
        buf = io.BytesIO()
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                buf.write(chunk["data"])
        return buf.getvalue()

    try:
        loop = asyncio.new_event_loop()
        try:
            audio_bytes = loop.run_until_complete(_run())
            return audio_bytes if audio_bytes else None
        finally:
            loop.close()
    except Exception as e:
        print(f"[Arabic TTS Warning]: {e}")
        return None


def speak_windows_sapi_fallback(clean_text: str):
    try:
        escaped = clean_text.replace("'", "''")
        cmd = (
            "Add-Type -AssemblyName System.Speech; "
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            f"$s.Speak('{escaped}');"
        )
        creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        subprocess.run(["powershell", "-NoProfile", "-Command", cmd], creationflags=creation_flags, timeout=25)
    except Exception:
        pass


def download_with_progress(url: str, dest_path: str, min_bytes: int, label: str):
    if os.path.exists(dest_path) and os.path.getsize(dest_path) >= min_bytes:
        return
    if os.path.exists(dest_path):
        os.remove(dest_path)

    tmp_path = dest_path + ".tmp"
    print(f"[Downloading]: {label}...")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as resp, open(tmp_path, "wb") as out:
        total = int(resp.headers.get("Content-Length", 0))
        downloaded = 0
        last_pct = -1
        while True:
            chunk = resp.read(1024 * 256)
            if not chunk:
                break
            out.write(chunk)
            downloaded += len(chunk)
            if total > 0:
                pct = int(downloaded * 100 / total)
                if pct >= last_pct + 10:
                    print(f"  {label}: {pct}%")
                    last_pct = pct

    if os.path.getsize(tmp_path) < min_bytes:
        os.remove(tmp_path)
        raise RuntimeError(f"Download of {label} was incomplete.")

    os.replace(tmp_path, dest_path)


def ensure_kokoro_files():
    download_with_progress(
        "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx",
        MODEL_PATH,
        min_bytes=300_000_000,
        label="kokoro-v1.0.onnx",
    )
    download_with_progress(
        "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin",
        VOICES_PATH,
        min_bytes=25_000_000,
        label="voices-v1.0.bin",
    )


def toggle_voice_mute() -> str:
    global voice_muted, current_amplitude
    voice_muted = not voice_muted
    if voice_muted:
        current_amplitude = 0.0
        try:
            pygame.mixer.stop()
            pygame.mixer.music.stop()
        except Exception:
            pass
    state = "MUTED" if voice_muted else "UNMUTED"
    print(f"[Voice Audio]: {state}")
    return f"Voice audio {state.lower()}."


def voice_worker():
    global current_amplitude, emma_subtitle
    try:
        ensure_kokoro_files()
        kokoro = Kokoro(MODEL_PATH, VOICES_PATH)

        voice_profiles = {
            "us": (
                kokoro.get_voice_style("af_heart") * 0.65 + kokoro.get_voice_style("af_bella") * 0.35,
                "en-us",
            ),
            "uk": (
                kokoro.get_voice_style("bf_emma") * 0.70 + kokoro.get_voice_style("bf_alice") * 0.30,
                "en-gb",
            ),
            "es": (kokoro.get_voice_style("ef_dora"), "es"),
            "fr": (kokoro.get_voice_style("ff_siwis"), "fr-fr"),
            "it": (kokoro.get_voice_style("if_sara"), "it"),
            "pt": (kokoro.get_voice_style("pf_dora"), "pt-br"),
        }

        pygame.mixer.quit()
        pygame.mixer.init(frequency=24000, size=-16, channels=1, buffer=2048)

        emma_subtitle = "Hi! I'm Emma. Click 'Arabic: OFF/ON' [Ctrl+L] anytime to switch Arabic replies & voice!"
    except Exception as e:
        print(f"[Kokoro Init Error]: {e}")
        emma_subtitle = f"Voice setup error: {e}"
        return

    while True:
        item = speech_queue.get()
        if item is None:
            break

        text, profile_key = item
        if voice_muted:
            speech_queue.task_done()
            continue

        clean_text = re.sub(r"[*#_`~]", "", text)
        clean_text = re.sub(r"\s+", " ", clean_text).strip()
        if not clean_text:
            speech_queue.task_done()
            continue

        try:
            if profile_key == "ar":
                mp3_bytes = synthesize_arabic_audio(clean_text)
                if mp3_bytes and not voice_muted:
                    mp3_buf = io.BytesIO(mp3_bytes)
                    pygame.mixer.music.load(mp3_buf, "mp3")
                    pygame.mixer.music.play()
                    t_tick = 0.0
                    while pygame.mixer.music.get_busy() and not voice_muted:
                        t_tick += 0.28
                        current_amplitude = 0.32 + 0.25 * abs(math.sin(t_tick))
                        pygame.time.wait(20)
                    if voice_muted:
                        pygame.mixer.music.stop()
                elif not voice_muted:
                    speak_windows_sapi_fallback(clean_text)
            else:
                style_vec, lang_code = voice_profiles.get(profile_key or "us", voice_profiles["us"])
                samples, samplerate = kokoro.create(
                    clean_text,
                    voice=style_vec,
                    speed=1.05,
                    lang=lang_code,
                )

                fade_len = min(int(samplerate * 0.01), len(samples) // 4)
                if fade_len > 0:
                    ramp = np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
                    samples[:fade_len] *= ramp
                    samples[-fade_len:] *= ramp[::-1]

                wav_buffer = io.BytesIO()
                sf.write(wav_buffer, samples, samplerate, format="WAV", subtype="PCM_16")
                wav_buffer.seek(0)

                if not voice_muted:
                    sound = pygame.mixer.Sound(wav_buffer)
                    channel = sound.play()

                    step = int(samplerate * 0.025)
                    idx = 0
                    while channel.get_busy() and not voice_muted:
                        if idx < len(samples):
                            chunk = samples[idx : idx + step]
                            rms = float(np.sqrt(np.mean(np.square(chunk))))
                            current_amplitude = min(1.0, rms * 6.5)
                            idx += step
                        pygame.time.wait(20)
                    if voice_muted:
                        channel.stop()
        except Exception as e:
            print(f"[Voice Playback Error]: {e}")
        finally:
            current_amplitude = 0.0
            speech_queue.task_done()


def finish_turn(user_text: str, final_text: str, engine_label: str, op_mode: str, t_start: int):
    global emma_subtitle, last_emma_reply, is_thinking
    default_en = ACCENT_PRESETS[current_english_accent_idx]
    emma_subtitle = final_text
    last_emma_reply = final_text
    latency_s = (pygame.time.get_ticks() - t_start) / 1000.0
    print(f"Emma [{op_mode.upper()} | {engine_label} | {latency_s:.2f}s]: {final_text}\n")
    if not voice_muted:
        profile = detect_speech_profile(final_text, user_text, default_en)
        speech_queue.put((final_text, profile))
    record_turn(user_text, final_text, op_mode)
    is_thinking = False


def ask_emma(user_text: str):
    global is_thinking, emma_subtitle, ACTIVE_MODEL, cloud_cooldown_until, google_search_supported
    is_thinking = True
    emma_subtitle = "..."
    t_start = pygame.time.get_ticks()

    op_mode = OP_MODES[op_mode_idx]
    eng_mode = ENGINE_MODES[engine_mode_idx]

    if op_mode == "rag":
        rag_context = retrieve_rag_context(user_text, top_k=4)
        if not rag_context:
            no_match = (
                "لم أجد معلومات مطابقة لذلك في ملفات المعرفة الخاصة بك."
                if (arabic_mode_enabled or contains_arabic(user_text))
                else "I could not find any matching information for that in your knowledge files."
            )
            finish_turn(user_text, no_match, "PGVector-NoMatch", op_mode, t_start)
            return
        augmented_prompt = (
            f"Knowledge Base Excerpts:\n{rag_context}\n\n"
            f"Question (answer strictly from the excerpts above): {user_text}"
        )
        use_google_search = False

    elif op_mode == "web":
        if google_search_supported and client is not None and eng_mode != "local":
            augmented_prompt = user_text
            use_google_search = True
        else:
            ddgs_ctx = fetch_ddgs_web_context(user_text, max_results=4)
            if not ddgs_ctx:
                no_web = (
                    "لم يرجع البحث المباشر على الويب أي نتائج حالياً."
                    if (arabic_mode_enabled or contains_arabic(user_text))
                    else "Live web search returned no results right now. Please try rephrasing your search."
                )
                finish_turn(user_text, no_web, "Web-Empty", op_mode, t_start)
                return
            augmented_prompt = f"Live Web Search Results:\n{ddgs_ctx}\n\nUser question: {user_text}"
            use_google_search = False

    else:
        augmented_prompt = user_text
        use_google_search = False

    if eng_mode == "local" or client is None:
        local_reply = query_local_ollama(augmented_prompt, op_mode)
        if local_reply:
            finish_turn(user_text, local_reply, f"Local:{LOCAL_OLLAMA_MODEL}", op_mode, t_start)
            return
        emma_subtitle = "Local Ollama server not responding. Make sure Ollama is running."
        is_thinking = False
        return

    last_err = ""
    if time.time() >= cloud_cooldown_until:
        for model_name in CLOUD_MODELS:
            ACTIVE_MODEL = model_name
            full_reply = ""
            web_queries_used: list[str] = []
            try:
                chat = create_chat(model_name, op_mode, use_google_search_tool=use_google_search)
                for chunk in chat.send_message_stream(augmented_prompt):
                    token_text = chunk.text or ""
                    full_reply += token_text
                    emma_subtitle = full_reply.strip()

                    candidates = getattr(chunk, "candidates", None) or []
                    for cand in candidates:
                        gm = getattr(cand, "grounding_metadata", None)
                        queries = getattr(gm, "web_search_queries", None) if gm else None
                        if queries:
                            for q in queries:
                                if q not in web_queries_used:
                                    web_queries_used.append(q)

                final_text = full_reply.strip()
                if not final_text:
                    raise RuntimeError("Empty response")

                if web_queries_used:
                    print(f"[Google Search Grounded]: {', '.join(web_queries_used)}")

                finish_turn(user_text, final_text, model_name, op_mode, t_start)
                return

            except Exception as e:
                last_err = str(e)
                if len(full_reply.strip()) >= 15:
                    finish_turn(user_text, full_reply.strip(), model_name, op_mode, t_start)
                    return

                if op_mode == "web" and use_google_search:
                    print(f"[Google Search tool unavailable on {model_name} -> caching DDGS Web mode]")
                    google_search_supported = False
                    use_google_search = False
                    ddgs_ctx = fetch_ddgs_web_context(user_text, max_results=4)
                    if ddgs_ctx:
                        augmented_prompt = f"Live Web Search Results:\n{ddgs_ctx}\n\nUser question: {user_text}"
                        continue

                if "503" in last_err or "unavailable" in last_err.lower() or "429" in last_err:
                    print(f"[Cloud {model_name} busy -> trying next model]")
                    continue

                print(f"[Cloud {model_name} error ({last_err[:60]}) -> trying next model]")

        cloud_cooldown_until = time.time() + 45.0
    else:
        print("[Cloud in 45s cooldown -> routing to Local Ollama]")

    if eng_mode == "hybrid" and LOCAL_OLLAMA_MODEL:
        local_reply = query_local_ollama(augmented_prompt, op_mode)
        if local_reply:
            finish_turn(user_text, local_reply, f"Local:{LOCAL_OLLAMA_MODEL}", op_mode, t_start)
            return

    emma_subtitle = f"Engine unavailable ({last_err[:75]}). Press Ctrl+B to switch compute engine."
    is_thinking = False


# ==========================================
# 9. FULL MOUSE & KEYBOARD INPUT BUFFER (CURSOR, SELECTION, UNDO)
# ==========================================
class ChatInputState:
    def __init__(self):
        self.text = ""
        self.cursor = 0
        self.sel_anchor: int | None = None
        self.dragging = False
        self.undo_stack: list[tuple[str, int]] = []
        self.box_rect = (20.0, 18.0, 960.0, 56.0)
        self.text_start_x = 30.0
        self.visible_slice = (0, 0)
        self.is_rtl = False

    def _push_undo(self):
        if not self.undo_stack or self.undo_stack[-1][0] != self.text:
            self.undo_stack.append((self.text, self.cursor))
            if len(self.undo_stack) > 40:
                self.undo_stack.pop(0)

    def has_selection(self) -> bool:
        return self.sel_anchor is not None and self.sel_anchor != self.cursor

    def selection_range(self) -> tuple[int, int]:
        if not self.has_selection():
            return (self.cursor, self.cursor)
        return (min(self.sel_anchor, self.cursor), max(self.sel_anchor, self.cursor))

    def get_selected_text(self) -> str:
        a, b = self.selection_range()
        return self.text[a:b]

    def delete_selection(self) -> bool:
        if not self.has_selection():
            return False
        self._push_undo()
        a, b = self.selection_range()
        self.text = self.text[:a] + self.text[b:]
        self.cursor = a
        self.sel_anchor = None
        return True

    def insert(self, s: str):
        if not s:
            return
        self._push_undo()
        if self.has_selection():
            a, b = self.selection_range()
            self.text = self.text[:a] + s + self.text[b:]
            self.cursor = a + len(s)
        else:
            self.text = self.text[: self.cursor] + s + self.text[self.cursor :]
            self.cursor += len(s)
        self.sel_anchor = None

    def backspace(self, ctrl: bool = False):
        if self.delete_selection():
            return
        if self.cursor <= 0:
            return
        self._push_undo()
        if ctrl:
            i = self.cursor - 1
            while i > 0 and self.text[i - 1].isspace():
                i -= 1
            while i > 0 and not self.text[i - 1].isspace():
                i -= 1
            self.text = self.text[:i] + self.text[self.cursor :]
            self.cursor = i
        else:
            self.text = self.text[: self.cursor - 1] + self.text[self.cursor :]
            self.cursor -= 1

    def delete_forward(self, ctrl: bool = False):
        if self.delete_selection():
            return
        if self.cursor >= len(self.text):
            return
        self._push_undo()
        if ctrl:
            i = self.cursor
            n = len(self.text)
            while i < n and not self.text[i].isspace():
                i += 1
            while i < n and self.text[i].isspace():
                i += 1
            self.text = self.text[: self.cursor] + self.text[i:]
        else:
            self.text = self.text[: self.cursor] + self.text[self.cursor + 1 :]

    def move_cursor(self, new_pos: int, shift: bool = False):
        new_pos = max(0, min(len(self.text), new_pos))
        if shift:
            if self.sel_anchor is None:
                self.sel_anchor = self.cursor
        else:
            self.sel_anchor = None
        self.cursor = new_pos

    def move_word_left(self, shift: bool = False):
        i = self.cursor
        while i > 0 and self.text[i - 1].isspace():
            i -= 1
        while i > 0 and not self.text[i - 1].isspace():
            i -= 1
        self.move_cursor(i, shift)

    def move_word_right(self, shift: bool = False):
        i = self.cursor
        n = len(self.text)
        while i < n and not self.text[i].isspace():
            i += 1
        while i < n and self.text[i].isspace():
            i += 1
        self.move_cursor(i, shift)

    def select_all(self):
        self.sel_anchor = 0
        self.cursor = len(self.text)

    def undo(self):
        if self.undo_stack:
            self.text, self.cursor = self.undo_stack.pop()
            self.sel_anchor = None

    def clear(self):
        if self.text:
            self._push_undo()
        self.text = ""
        self.cursor = 0
        self.sel_anchor = None

    def index_from_mouse_x(self, mx: float, font) -> int:
        start_idx, end_idx = self.visible_slice
        visible_str = self.text[start_idx:end_idx]
        if not visible_str:
            return 0
        if self.is_rtl:
            right_edge = self.box_rect[2] - 14.0
            rel_from_right = max(0.0, right_edge - mx)
            best_offset = 0
            best_dist = float("inf")
            for k in range(len(visible_str) + 1):
                w = font.size(shape_display_text(visible_str[:k]))[0]
                dist = abs(w - rel_from_right)
                if dist < best_dist:
                    best_dist = dist
                    best_offset = k
            return start_idx + best_offset

        rel_x = max(0.0, mx - self.text_start_x)
        best_offset = 0
        best_dist = float("inf")
        for k in range(len(visible_str) + 1):
            w = font.size(visible_str[:k])[0]
            dist = abs(w - rel_x)
            if dist < best_dist:
                best_dist = dist
                best_offset = k
        return start_idx + best_offset


# ==========================================
# 10. FLICKER-FREE CACHED OPENGL HUD + WATERMARK + WINDOW CONTROLS
# ==========================================
_text_cache: dict[tuple[str, tuple[int, int, int], str], tuple[int, int, int]] = {}
hud_buttons: list[tuple[str, float, float, float, float]] = []
subtitle_box_rect = (20.0, 500.0, 960.0, 665.0)


def draw_text_2d(
    font,
    text: str,
    x: float,
    y: float,
    color=(230, 245, 255),
    font_tag: str = "md",
    alpha: float = 1.0,
) -> tuple[int, int]:
    if not text:
        return (0, 0)
    key = (text, color, font_tag)
    if key not in _text_cache:
        if len(_text_cache) > 180:
            old_key = next(iter(_text_cache))
            glDeleteTextures([_text_cache.pop(old_key)[0]])

        surface = font.render(text, True, color)
        text_data = pygame.image.tobytes(surface, "RGBA", True)
        w, h = surface.get_size()

        tex_id = glGenTextures(1)
        glBindTexture(GL_TEXTURE_2D, tex_id)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, text_data)
        _text_cache[key] = (tex_id, w, h)
    else:
        tex_id, w, h = _text_cache[key]
        glBindTexture(GL_TEXTURE_2D, tex_id)

    glEnable(GL_TEXTURE_2D)
    glColor4f(1.0, 1.0, 1.0, alpha)
    glBegin(GL_QUADS)
    glTexCoord2f(0, 0); glVertex2f(x, y)
    glTexCoord2f(1, 0); glVertex2f(x + w, y)
    glTexCoord2f(1, 1); glVertex2f(x + w, y + h)
    glTexCoord2f(0, 1); glVertex2f(x, y + h)
    glEnd()
    glDisable(GL_TEXTURE_2D)
    return (w, h)


def draw_pill_button(
    small_font,
    action_id: str,
    label: str,
    x: float,
    y: float,
    is_active: bool,
    theme: dict,
    mouse_gl: tuple[int, int],
    box_h: float = 24.0,
    pad_x: float = 8.0,
    active_override: tuple[float, float, float, float] | None = None,
) -> float:
    tw, th = small_font.size(label)
    box_w = tw + pad_x * 2
    x1, y1, x2, y2 = x, y, x + box_w, y + box_h

    mx, my = mouse_gl
    hovered = (x1 <= mx <= x2) and (y1 <= my <= y2)

    if is_active:
        bg_col = active_override or theme["pill_active"]
    elif hovered:
        r, g, b, _ = theme["pill_bg"]
        bg_col = (min(1.0, r + 0.08), min(1.0, g + 0.08), min(1.0, b + 0.08), 0.95)
    else:
        bg_col = theme["pill_bg"]

    glColor4f(*bg_col)
    glBegin(GL_QUADS)
    glVertex2f(x1, y1); glVertex2f(x2, y1)
    glVertex2f(x2, y2); glVertex2f(x1, y2)
    glEnd()

    br, bg, bb, _ = theme["border"]
    glColor4f(br, bg, bb, 1.0 if (is_active or hovered) else 0.55)
    glBegin(GL_LINE_LOOP)
    glVertex2f(x1, y1); glVertex2f(x2, y1)
    glVertex2f(x2, y2); glVertex2f(x1, y2)
    glEnd()

    txt_color = (255, 255, 255) if (is_active or hovered) else theme["meta_text"]
    draw_text_2d(small_font, label, x1 + pad_x, y1 + (box_h - th) / 2.0, txt_color, font_tag="pill")

    hud_buttons.append((action_id, x1, y1, x2, y2))
    return x2 + 6


def draw_background_watermark(width: int, height: int, watermark_font, theme: dict):
    glMatrixMode(GL_PROJECTION)
    glPushMatrix()
    glLoadIdentity()
    gluOrtho2D(0, width, 0, height)
    glMatrixMode(GL_MODELVIEW)
    glPushMatrix()
    glLoadIdentity()
    glDisable(GL_DEPTH_TEST)
    glEnable(GL_BLEND)
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)

    tw, th = watermark_font.size(BG_WATERMARK_TEXT)
    wm_x = (width - tw) / 2.0
    wm_y = (height - th) / 2.0 - 10.0
    draw_text_2d(
        watermark_font,
        BG_WATERMARK_TEXT,
        wm_x,
        wm_y,
        color=theme["watermark"],
        font_tag="bg_wm",
        alpha=0.14,
    )

    glDisable(GL_BLEND)
    glEnable(GL_DEPTH_TEST)
    glPopMatrix()
    glMatrixMode(GL_PROJECTION)
    glPopMatrix()
    glMatrixMode(GL_MODELVIEW)


def draw_hud(
    width: int,
    height: int,
    input_font,
    sub_font,
    small_font,
    input_state: ChatInputState,
    subtitle: str,
    accent_label: str,
    theme: dict,
    shape_name: str,
    mouse_gl: tuple[int, int],
    is_maximized: bool,
):
    global hud_buttons, subtitle_box_rect
    hud_buttons = []

    glMatrixMode(GL_PROJECTION)
    glPushMatrix()
    glLoadIdentity()
    gluOrtho2D(0, width, 0, height)
    glMatrixMode(GL_MODELVIEW)
    glPushMatrix()
    glLoadIdentity()
    glDisable(GL_DEPTH_TEST)
    glEnable(GL_BLEND)
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)

    # -------------------------------------------------
    # 1. TOP-RIGHT WINDOW & AUDIO CONTROLS (MINIMIZE, MAXIMIZE, MUTE)
    # -------------------------------------------------
    top_bar_y = height - 32.0
    mute_label = "Mute: ON [Ctrl+U]" if voice_muted else "Mute: OFF [Ctrl+U]"
    max_label = "Restore" if is_maximized else "Max"
    min_label = "Min"

    ctrl_w = (
        small_font.size(mute_label)[0] + 16
        + small_font.size(min_label)[0] + 16
        + small_font.size(max_label)[0] + 16
        + 12
    )
    ctrl_x = max(20.0, width - 20.0 - ctrl_w)
    ctrl_x = draw_pill_button(
        small_font,
        "toggle_mute",
        mute_label,
        ctrl_x,
        top_bar_y,
        voice_muted,
        theme,
        mouse_gl,
        box_h=22.0,
        active_override=(0.75, 0.22, 0.25, 0.95),
    )
    ctrl_x = draw_pill_button(
        small_font,
        "win_min",
        min_label,
        ctrl_x,
        top_bar_y,
        False,
        theme,
        mouse_gl,
        box_h=22.0,
    )
    draw_pill_button(
        small_font,
        "win_max",
        max_label,
        ctrl_x,
        top_bar_y,
        is_maximized,
        theme,
        mouse_gl,
        box_h=22.0,
    )

    # -------------------------------------------------
    # 2. SUBTITLE AREA (ARABIC RTL + ENGLISH LTR WRAPPING)
    # -------------------------------------------------
    wrap_cols = max(65, int((width - 60) / 8.5))
    sub_is_rtl = contains_arabic(subtitle)
    full_sub = f"Emma: {subtitle}" if not sub_is_rtl else f"إيما: {subtitle}"
    wrapped_lines = textwrap.wrap(full_sub, width=wrap_cols)[:8]
    line_step = 21
    top_y = height - 58.0
    subtitle_box_rect = (20.0, top_y - len(wrapped_lines) * line_step, width - 20.0, height - 34.0)

    for idx, line in enumerate(wrapped_lines):
        shaped_line = shape_display_text(line)
        if sub_is_rtl:
            lw = sub_font.size(shaped_line)[0]
            draw_x = max(24.0, width - 26.0 - lw)
        else:
            draw_x = 24.0
        draw_text_2d(sub_font, shaped_line, draw_x, top_y - idx * line_step, theme["sub_text"], font_tag="sub")

    # -------------------------------------------------
    # 3. BOTTOM INPUT BOX + MOUSE-ACTION BUTTONS (PASTE, COPY, CLEAR, SEND)
    # -------------------------------------------------
    send_w = small_font.size("Send")[0] + 22
    clear_w = small_font.size("Clr")[0] + 16
    copy_w = small_font.size("Copy")[0] + 16
    paste_w = small_font.size("Paste")[0] + 16
    right_actions_total = send_w + clear_w + copy_w + paste_w + 24

    box_x1, box_y1 = 20.0, 18.0
    box_x2, box_y2 = width - 20.0 - right_actions_total, 56.0
    input_state.box_rect = (box_x1, box_y1, box_x2, box_y2)

    glColor4f(*theme["hud_bg"])
    glBegin(GL_QUADS)
    glVertex2f(box_x1, box_y1); glVertex2f(box_x2, box_y1)
    glVertex2f(box_x2, box_y2); glVertex2f(box_x1, box_y2)
    glEnd()

    glColor4f(*theme["border"])
    glBegin(GL_LINE_LOOP)
    glVertex2f(box_x1, box_y1); glVertex2f(box_x2, box_y1)
    glVertex2f(box_x2, box_y2); glVertex2f(box_x1, box_y2)
    glEnd()

    act_x = box_x2 + 6.0
    act_y = 22.0
    act_x = draw_pill_button(small_font, "act_paste", "Paste", act_x, act_y, False, theme, mouse_gl, box_h=30.0, pad_x=8.0)
    act_x = draw_pill_button(small_font, "act_copy", "Copy", act_x, act_y, False, theme, mouse_gl, box_h=30.0, pad_x=8.0)
    act_x = draw_pill_button(small_font, "act_clear", "Clr", act_x, act_y, False, theme, mouse_gl, box_h=30.0, pad_x=8.0)
    draw_pill_button(small_font, "act_send", "Send", act_x, act_y, bool(input_state.text.strip()), theme, mouse_gl, box_h=30.0, pad_x=11.0)

    max_visible_chars = max(24, int((box_x2 - box_x1 - 70) / 9.2))
    raw_txt = input_state.text
    input_state.is_rtl = contains_arabic(raw_txt)

    if not raw_txt:
        input_state.visible_slice = (0, 0)
        cursor_blink = "|" if (pygame.time.get_ticks() // 500) % 2 == 0 else ""
        placeholder = (
            f"اكتب سؤالك بالعربية أو الإنجليزية...{cursor_blink}"
            if arabic_mode_enabled
            else f"Type (EN / العربية) or click Paste...{cursor_blink}"
        )
        draw_text_2d(input_font, shape_display_text(placeholder), box_x1 + 10.0, 27.0, (170, 195, 215), font_tag="in_ph")
    else:
        if len(raw_txt) <= max_visible_chars:
            start_idx, end_idx = 0, len(raw_txt)
        else:
            half = max_visible_chars // 2
            start_idx = max(0, min(len(raw_txt) - max_visible_chars, input_state.cursor - half))
            end_idx = start_idx + max_visible_chars
        input_state.visible_slice = (start_idx, end_idx)
        vis_str = raw_txt[start_idx:end_idx]
        rel_cursor = max(0, min(len(vis_str), input_state.cursor - start_idx))

        if input_state.is_rtl:
            shaped_vis = shape_display_text(vis_str)
            tw, th = input_font.size(shaped_vis)
            draw_x = max(box_x1 + 10.0, box_x2 - 12.0 - tw)
            input_state.text_start_x = draw_x

            if input_state.has_selection():
                sa, sb = input_state.selection_range()
                va = max(start_idx, sa) - start_idx
                vb = min(end_idx, sb) - start_idx
                if vb > va:
                    w_before = input_font.size(shape_display_text(vis_str[:va]))[0]
                    w_after = input_font.size(shape_display_text(vis_str[:vb]))[0]
                    sx2 = (box_x2 - 12.0) - w_before
                    sx1 = (box_x2 - 12.0) - w_after
                    glColor4f(*theme["sel_bg"])
                    glBegin(GL_QUADS)
                    glVertex2f(sx1, 23.0); glVertex2f(sx2, 23.0)
                    glVertex2f(sx2, 51.0); glVertex2f(sx1, 51.0)
                    glEnd()

            draw_text_2d(input_font, shaped_vis, draw_x, 27.0, (255, 255, 255), font_tag="in")

            if (pygame.time.get_ticks() // 500) % 2 == 0:
                w_before_cursor = input_font.size(shape_display_text(vis_str[:rel_cursor]))[0]
                cx = (box_x2 - 12.0) - w_before_cursor
                glColor4f(1.0, 1.0, 1.0, 0.95)
                glBegin(GL_LINES)
                glVertex2f(cx, 24.0); glVertex2f(cx, 50.0)
                glEnd()
        else:
            prefix = "You: "
            prefix_w = input_font.size(prefix)[0]
            draw_text_2d(input_font, prefix, box_x1 + 10.0, 27.0, theme["meta_text"], font_tag="in_pfx")
            text_x = box_x1 + 10.0 + prefix_w
            input_state.text_start_x = text_x

            if input_state.has_selection():
                sa, sb = input_state.selection_range()
                va = max(start_idx, sa) - start_idx
                vb = min(end_idx, sb) - start_idx
                if vb > va:
                    sx1 = text_x + input_font.size(vis_str[:va])[0]
                    sx2 = text_x + input_font.size(vis_str[:vb])[0]
                    glColor4f(*theme["sel_bg"])
                    glBegin(GL_QUADS)
                    glVertex2f(sx1, 23.0); glVertex2f(sx2, 23.0)
                    glVertex2f(sx2, 51.0); glVertex2f(sx1, 51.0)
                    glEnd()

            draw_text_2d(input_font, vis_str, text_x, 27.0, (255, 255, 255), font_tag="in")

            if (pygame.time.get_ticks() // 500) % 2 == 0:
                cx = text_x + input_font.size(vis_str[:rel_cursor])[0]
                glColor4f(1.0, 1.0, 1.0, 0.95)
                glBegin(GL_LINES)
                glVertex2f(cx, 24.0); glVertex2f(cx, 50.0)
                glEnd()

    # -------------------------------------------------
    # 4. CLICKABLE HUD PILLS ROW ABOVE INPUT BAR (y = 63..87)
    # -------------------------------------------------
    pill_y = 63.0
    cur_x = 20.0
    current_op = OP_MODES[op_mode_idx]

    cur_x = draw_pill_button(small_font, "mode_0", "1: EMMA", cur_x, pill_y, current_op == "emma", theme, mouse_gl)
    cur_x = draw_pill_button(small_font, "mode_1", "2: RAG", cur_x, pill_y, current_op == "rag", theme, mouse_gl)
    cur_x = draw_pill_button(small_font, "mode_2", "3: WEB", cur_x, pill_y, current_op == "web", theme, mouse_gl)
    cur_x += 4.0

    ar_label = "Arabic: ON [Ctrl+L]" if arabic_mode_enabled else "Arabic: OFF [Ctrl+L]"
    cur_x = draw_pill_button(
        small_font,
        "toggle_arabic",
        ar_label,
        cur_x,
        pill_y,
        arabic_mode_enabled,
        theme,
        mouse_gl,
        active_override=(0.14, 0.56, 0.34, 0.95),
    )
    cur_x += 4.0

    cur_x = draw_pill_button(small_font, "cycle_theme", f"Theme: {theme['name']}", cur_x, pill_y, False, theme, mouse_gl)
    cur_x = draw_pill_button(small_font, "cycle_shape", f"Shape: {shape_name}", cur_x, pill_y, False, theme, mouse_gl)
    cur_x = draw_pill_button(
        small_font,
        "cycle_engine",
        f"Engine: {ENGINE_MODES[engine_mode_idx].upper()}",
        cur_x,
        pill_y,
        False,
        theme,
        mouse_gl,
    )
    cur_x = draw_pill_button(small_font, "cycle_voice", f"Voice: {accent_label}", cur_x, pill_y, False, theme, mouse_gl)

    if current_op == "rag" and cur_x + 120 < width:
        draw_text_2d(small_font, rag_status_text, cur_x + 4.0, pill_y + 4.0, theme["meta_text"], font_tag="sm")

    glDisable(GL_BLEND)
    glEnable(GL_DEPTH_TEST)
    glPopMatrix()
    glMatrixMode(GL_PROJECTION)
    glPopMatrix()
    glMatrixMode(GL_MODELVIEW)


def _draw_icosahedron(radius: float):
    t = (1.0 + math.sqrt(5.0)) / 2.0
    raw_verts = [
        (-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0),
        (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
        (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1),
    ]
    scale = radius / math.sqrt(1.0 + t * t)
    verts = [(x * scale, y * scale, z * scale) for x, y, z in raw_verts]
    faces = [
        (0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11),
        (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
        (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9),
        (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1),
    ]
    glBegin(GL_LINES)
    for a, b, c in faces:
        glVertex3f(*verts[a]); glVertex3f(*verts[b])
        glVertex3f(*verts[b]); glVertex3f(*verts[c])
        glVertex3f(*verts[c]); glVertex3f(*verts[a])
    glEnd()


def _draw_torus(major_r: float, minor_r: float, major_seg: int = 36, minor_seg: int = 18):
    for i in range(major_seg):
        theta0 = 2.0 * math.pi * i / major_seg
        theta1 = 2.0 * math.pi * (i + 1) / major_seg
        glBegin(GL_LINE_LOOP)
        for j in range(minor_seg):
            phi = 2.0 * math.pi * j / minor_seg
            r = major_r + minor_r * math.cos(phi)
            z = minor_r * math.sin(phi)
            glVertex3f(r * math.cos(theta0), r * math.sin(theta0), z)
        glEnd()
        glBegin(GL_LINES)
        for j in range(0, minor_seg, 2):
            phi = 2.0 * math.pi * j / minor_seg
            r = major_r + minor_r * math.cos(phi)
            z = minor_r * math.sin(phi)
            glVertex3f(r * math.cos(theta0), r * math.sin(theta0), z)
            glVertex3f(r * math.cos(theta1), r * math.sin(theta1), z)
        glEnd()


def _draw_dna_helix(angle: float, amplitude: float):
    points = 54
    height_span = 2.5
    radius = 0.65 + amplitude * 0.35
    twist = 3.2 * math.pi
    strand_a = []
    strand_b = []
    for i in range(points):
        frac = i / (points - 1)
        y = -height_span / 2.0 + frac * height_span
        theta = frac * twist + math.radians(angle * 1.4)
        strand_a.append((radius * math.cos(theta), y, radius * math.sin(theta)))
        strand_b.append((radius * math.cos(theta + math.pi), y, radius * math.sin(theta + math.pi)))

    glBegin(GL_LINE_STRIP)
    for p in strand_a:
        glVertex3f(*p)
    glEnd()

    glBegin(GL_LINE_STRIP)
    for p in strand_b:
        glVertex3f(*p)
    glEnd()

    glBegin(GL_LINES)
    for i in range(0, points, 3):
        glVertex3f(*strand_a[i])
        glVertex3f(*strand_b[i])
    glEnd()


def draw_emma_avatar(angle: float, amplitude: float, thinking: bool, op_mode: str, shape_name: str, theme: dict):
    glLoadIdentity()
    glTranslatef(0.0, -0.05, -4.8)

    if thinking:
        primary = (0.96, 0.66, 0.22)
        secondary = (1.0, 0.82, 0.45)
    elif voice_muted:
        primary = (0.55, 0.58, 0.64)
        secondary = (0.72, 0.75, 0.80)
    elif op_mode == "rag":
        primary = (0.15, 0.90 + amplitude * 0.10, 0.65)
        secondary = (0.45, 1.0, 0.80)
    elif op_mode == "web":
        primary = (0.58 + amplitude * 0.28, 0.56, 1.0)
        secondary = (0.78, 0.75, 1.0)
    else:
        br, bg, bb, _ = theme["border"]
        primary = (min(1.0, br + amplitude * 0.25), min(1.0, bg + amplitude * 0.15), min(1.0, bb))
        secondary = (min(1.0, br + 0.2), min(1.0, bg + 0.2), min(1.0, bb + 0.2))

    glColor3f(*primary)

    if shape_name == "Icosahedron":
        glRotatef(angle * 0.55, 0.3, 1.0, 0.2)
        _draw_icosahedron(0.95 + amplitude * 0.32)
        glPushMatrix()
        glRotatef(75 + angle * 0.8, 1.0, 0.2, 0.0)
        glColor3f(*secondary)
        glBegin(GL_LINE_LOOP)
        ring_radius = 1.32 + amplitude * 0.50
        for i in range(64):
            theta = 2.0 * np.pi * i / 64
            glVertex3f(ring_radius * np.cos(theta), ring_radius * np.sin(theta), 0.0)
        glEnd()
        glPopMatrix()

    elif shape_name == "Torus":
        glRotatef(35 + angle * 0.45, 1.0, 0.6, 0.2)
        _draw_torus(0.88 + amplitude * 0.18, 0.30 + amplitude * 0.14)
        glColor3f(*secondary)
        quadric = gluNewQuadric()
        gluQuadricDrawStyle(quadric, GLU_LINE)
        gluSphere(quadric, 0.34 + amplitude * 0.18, 14, 14)

    elif shape_name == "DNA Helix":
        glRotatef(12.0, 0.0, 0.0, 1.0)
        _draw_dna_helix(angle, amplitude)

    else:
        glRotatef(angle * 0.4, 0.2, 1.0, 0.1)
        quadric = gluNewQuadric()
        gluQuadricDrawStyle(quadric, GLU_LINE)
        gluSphere(quadric, 0.90 + (amplitude * 0.32), 24, 24)

        glPushMatrix()
        glRotatef(90 + angle, 1.0, 0.3, 0.0)
        glColor3f(*secondary)
        glBegin(GL_LINE_LOOP)
        ring_radius = 1.25 + (amplitude * 0.50)
        for i in range(64):
            theta = 2.0 * np.pi * i / 64
            glVertex3f(ring_radius * np.cos(theta), ring_radius * np.sin(theta), 0.0)
        glEnd()
        glPopMatrix()


def main():
    global current_english_accent_idx, emma_subtitle, engine_mode_idx, cloud_cooldown_until, bg_theme_idx, avatar_shape_idx
    pygame.init()
    pygame.font.init()

    pygame.display.gl_set_attribute(pygame.GL_DOUBLEBUFFER, 1)
    pygame.display.gl_set_attribute(pygame.GL_MULTISAMPLEBUFFERS, 1)
    pygame.display.gl_set_attribute(pygame.GL_MULTISAMPLESAMPLES, 4)

    windowed_size = (1060, 690)
    display = list(windowed_size)
    is_maximized = False

    pygame.display.set_mode(tuple(display), DOUBLEBUF | OPENGL | RESIZABLE, vsync=1)
    pygame.display.set_caption("Hand-in-Sand | Emma AI (English + العربية)")
    pygame.key.set_repeat(360, 32)

    threading.Thread(target=warm_up_ollama, args=(LOCAL_OLLAMA_MODEL,), daemon=True).start()
    threading.Thread(target=rebuild_rag_index, daemon=True).start()
    threading.Thread(target=voice_worker, daemon=True).start()

    input_font = pygame.font.SysFont("segoeui", 18)
    sub_font = pygame.font.SysFont("segoeui", 15)
    small_font = pygame.font.SysFont("segoeui", 13)
    watermark_font = pygame.font.SysFont("segoeui", 62, bold=True)

    glEnable(GL_DEPTH_TEST)

    def apply_viewport(w: int, h: int):
        glViewport(0, 0, max(1, w), max(1, h))
        glMatrixMode(GL_PROJECTION)
        glLoadIdentity()
        gluPerspective(45, (max(1, w) / max(1, h)), 0.1, 50.0)
        glMatrixMode(GL_MODELVIEW)

    apply_viewport(display[0], display[1])

    clock = pygame.time.Clock()
    angle = 0.0
    input_state = ChatInputState()
    last_click_ts = 0

    def submit_current_input():
        msg = input_state.text.strip()
        if msg and not is_thinking:
            print(f"You: {msg}")
            input_state.clear()
            threading.Thread(target=ask_emma, args=(msg,), daemon=True).start()

    while True:
        mx, my = pygame.mouse.get_pos()
        mouse_gl = (mx, display[1] - my)

        for event in pygame.event.get():
            if event.type == QUIT:
                pygame.quit()
                return

            elif event.type == VIDEORESIZE:
                display[0], display[1] = max(760, event.w), max(520, event.h)
                if not is_maximized:
                    windowed_size = (display[0], display[1])
                apply_viewport(display[0], display[1])

            elif event.type == MOUSEBUTTONDOWN:
                click_x = float(event.pos[0])
                click_gl_y = float(display[1] - event.pos[1])

                if event.button == 1:
                    hit_button = None
                    for action_id, x1, y1, x2, y2 in hud_buttons:
                        if x1 <= click_x <= x2 and y1 <= click_gl_y <= y2:
                            hit_button = action_id
                            break

                    if hit_button:
                        if hit_button == "mode_0":
                            emma_subtitle = set_operation_mode(0)
                        elif hit_button == "mode_1":
                            emma_subtitle = set_operation_mode(1)
                        elif hit_button == "mode_2":
                            emma_subtitle = set_operation_mode(2)
                        elif hit_button == "toggle_arabic":
                            emma_subtitle = toggle_arabic_mode()
                        elif hit_button == "cycle_theme":
                            bg_theme_idx = (bg_theme_idx + 1) % len(BG_THEMES)
                            print(f"[Background Theme]: {BG_THEMES[bg_theme_idx]['name']}")
                        elif hit_button == "cycle_shape":
                            avatar_shape_idx = (avatar_shape_idx + 1) % len(AVATAR_SHAPES)
                            print(f"[Avatar Shape]: {AVATAR_SHAPES[avatar_shape_idx]}")
                        elif hit_button == "cycle_engine":
                            engine_mode_idx = (engine_mode_idx + 1) % len(ENGINE_MODES)
                            if client is not None:
                                cloud_cooldown_until = 0.0
                            emma_subtitle = f"Compute engine switched to {ENGINE_MODES[engine_mode_idx].upper()}."
                        elif hit_button == "cycle_voice":
                            current_english_accent_idx = (current_english_accent_idx + 1) % len(ACCENT_PRESETS)
                        elif hit_button == "toggle_mute":
                            emma_subtitle = toggle_voice_mute()
                        elif hit_button == "win_min":
                            pygame.display.iconify()
                        elif hit_button == "win_max":
                            is_maximized, new_sz = toggle_window_maximize(is_maximized, windowed_size)
                            display[0], display[1] = new_sz
                            apply_viewport(display[0], display[1])
                        elif hit_button == "act_paste":
                            pasted = re.sub(r"\s+", " ", get_clipboard_text()).strip()
                            if pasted:
                                input_state.insert(pasted)
                        elif hit_button == "act_copy":
                            to_copy = (
                                input_state.get_selected_text()
                                if input_state.has_selection()
                                else (input_state.text if input_state.text.strip() else last_emma_reply)
                            )
                            if to_copy:
                                set_clipboard_text(to_copy)
                                print(f"[Copied to Clipboard]: {to_copy[:80]}...")
                        elif hit_button == "act_clear":
                            input_state.clear()
                        elif hit_button == "act_send":
                            submit_current_input()
                        continue

                    bx1, by1, bx2, by2 = input_state.box_rect
                    if bx1 <= click_x <= bx2 and by1 <= click_gl_y <= by2:
                        now_ms = pygame.time.get_ticks()
                        if now_ms - last_click_ts < 350 and input_state.text:
                            input_state.select_all()
                            input_state.dragging = False
                        else:
                            idx = input_state.index_from_mouse_x(click_x, input_font)
                            shift_held = bool(pygame.key.get_mods() & KMOD_SHIFT)
                            input_state.move_cursor(idx, shift=shift_held)
                            input_state.sel_anchor = input_state.cursor if not shift_held else input_state.sel_anchor
                            input_state.dragging = True
                        last_click_ts = now_ms
                        continue

                    sx1, sy1, sx2, sy2 = subtitle_box_rect
                    if sx1 <= click_x <= sx2 and sy1 <= click_gl_y <= sy2 and last_emma_reply:
                        set_clipboard_text(last_emma_reply)
                        print("[Copied Emma's Reply to Clipboard]")

                elif event.button == 3:
                    pasted = re.sub(r"\s+", " ", get_clipboard_text()).strip()
                    if pasted:
                        input_state.insert(pasted)

            elif event.type == MOUSEBUTTONUP and event.button == 1:
                if input_state.dragging:
                    input_state.dragging = False
                    if input_state.sel_anchor == input_state.cursor:
                        input_state.sel_anchor = None

            elif event.type == MOUSEMOTION and input_state.dragging:
                drag_x = float(event.pos[0])
                idx = input_state.index_from_mouse_x(drag_x, input_font)
                input_state.cursor = idx

            elif event.type == KEYDOWN:
                ctrl = bool(event.mod & KMOD_CTRL)
                shift = bool(event.mod & KMOD_SHIFT)

                if event.key == K_F11:
                    is_maximized, new_sz = toggle_window_maximize(is_maximized, windowed_size)
                    display[0], display[1] = new_sz
                    apply_viewport(display[0], display[1])
                elif event.key == K_l and ctrl:
                    emma_subtitle = toggle_arabic_mode()
                elif event.key == K_u and ctrl:
                    emma_subtitle = toggle_voice_mute()
                elif event.key == K_a and ctrl and not shift:
                    input_state.select_all()
                elif event.key == K_a and ctrl and shift:
                    avatar_shape_idx = (avatar_shape_idx + 1) % len(AVATAR_SHAPES)
                    print(f"[Avatar Shape]: {AVATAR_SHAPES[avatar_shape_idx]}")
                elif event.key == K_z and ctrl:
                    input_state.undo()
                elif event.key == K_v and ctrl:
                    pasted = re.sub(r"\s+", " ", get_clipboard_text()).strip()
                    if pasted:
                        input_state.insert(pasted)
                elif event.key == K_c and ctrl:
                    to_copy = (
                        input_state.get_selected_text()
                        if input_state.has_selection()
                        else (input_state.text if input_state.text.strip() else last_emma_reply)
                    )
                    if to_copy:
                        set_clipboard_text(to_copy)
                        print(f"[Copied to Clipboard]: {to_copy[:80]}...")
                elif event.key == K_x and ctrl:
                    if input_state.has_selection():
                        set_clipboard_text(input_state.get_selected_text())
                        input_state.delete_selection()
                    elif input_state.text:
                        set_clipboard_text(input_state.text)
                        input_state.clear()
                elif event.key == K_LEFT:
                    if ctrl:
                        input_state.move_word_left(shift=shift)
                    else:
                        input_state.move_cursor(input_state.cursor - 1, shift=shift)
                elif event.key == K_RIGHT:
                    if ctrl:
                        input_state.move_word_right(shift=shift)
                    else:
                        input_state.move_cursor(input_state.cursor + 1, shift=shift)
                elif event.key == K_HOME:
                    input_state.move_cursor(0, shift=shift)
                elif event.key == K_END:
                    input_state.move_cursor(len(input_state.text), shift=shift)
                elif event.key == K_1 and ctrl:
                    emma_subtitle = set_operation_mode(0)
                elif event.key == K_2 and ctrl:
                    emma_subtitle = set_operation_mode(1)
                elif event.key == K_3 and ctrl:
                    emma_subtitle = set_operation_mode(2)
                elif event.key == K_m and ctrl:
                    emma_subtitle = set_operation_mode(op_mode_idx + 1)
                elif event.key == K_t and ctrl:
                    bg_theme_idx = (bg_theme_idx + 1) % len(BG_THEMES)
                    print(f"[Background Theme]: {BG_THEMES[bg_theme_idx]['name']}")
                elif event.key == K_b and ctrl:
                    engine_mode_idx = (engine_mode_idx + 1) % len(ENGINE_MODES)
                    if client is not None:
                        cloud_cooldown_until = 0.0
                    emma_subtitle = f"Compute engine switched to {ENGINE_MODES[engine_mode_idx].upper()}."
                elif event.key == K_TAB:
                    current_english_accent_idx = (current_english_accent_idx + 1) % len(ACCENT_PRESETS)
                elif event.key == K_r and ctrl:
                    emma_subtitle = "Re-indexing ./knowledge folder..."
                    threading.Thread(target=rebuild_rag_index, args=(shift,), daemon=True).start()
                elif event.key == K_DELETE and ctrl:
                    memory_store["facts"].clear()
                    memory_store["history"].clear()
                    save_memory(memory_store)
                    emma_subtitle = "Memory cleared! Starting fresh."
                elif event.key == K_DELETE:
                    input_state.delete_forward(ctrl=ctrl)
                elif event.key == K_BACKSPACE:
                    input_state.backspace(ctrl=ctrl)
                elif event.key == K_RETURN:
                    submit_current_input()
                elif not ctrl and event.unicode and event.unicode.isprintable():
                    input_state.insert(event.unicode)

        angle += 1.0
        accent_label = "AR (Salma)" if arabic_mode_enabled else ("US" if ACCENT_PRESETS[current_english_accent_idx] == "us" else "UK")
        current_theme = BG_THEMES[bg_theme_idx]
        current_shape = AVATAR_SHAPES[avatar_shape_idx]

        bg_r, bg_g, bg_b = current_theme["bg"]
        glClearColor(bg_r, bg_g, bg_b, 1.0)
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

        draw_background_watermark(display[0], display[1], watermark_font, current_theme)
        draw_emma_avatar(angle, current_amplitude, is_thinking, OP_MODES[op_mode_idx], current_shape, current_theme)
        draw_hud(
            display[0],
            display[1],
            input_font,
            sub_font,
            small_font,
            input_state,
            emma_subtitle,
            accent_label,
            current_theme,
            current_shape,
            mouse_gl,
            is_maximized,
        )
        pygame.display.flip()
        clock.tick(60)


if __name__ == "__main__":
    main()

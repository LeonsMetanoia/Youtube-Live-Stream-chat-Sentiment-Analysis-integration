import os
import time
import json
import threading
import asyncio
import collections
from typing import Optional
from urllib.parse import urlparse, parse_qs

from dotenv import load_dotenv
import requests
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

# ------------------ Load ENV ------------------
load_dotenv()
YTB_API_KEY = os.getenv("YTB_API_KEY")
MODEL_DIR = os.getenv("MODEL_DIR", "best_model")
MAX_LEN = int(os.getenv("MAX_LEN", "256"))

if not YTB_API_KEY:
    raise RuntimeError("YTB_API_KEY tidak ditemukan. Isi di file .env")

# ------------------ Label Mapping ------------------
ID2LABEL = {0: "non-bullying", 1: "bullying"}

# ------------------ FastAPI Init ------------------
app = FastAPI(title="YT Live Sentiment Inference")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_credentials=True,
    allow_methods=["*"], allow_headers=["*"],
)

# ------------------ Model Load ------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).to(device)
model.eval()

def classify_one(text: str):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=MAX_LEN)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        t0 = time.perf_counter_ns()
        outputs = model(**inputs)
        t1 = time.perf_counter_ns()
    logits = outputs.logits[0].detach().cpu()
    probs = torch.softmax(logits, dim=-1).numpy()
    label_id = int(probs.argmax())
    return {
        "label": ID2LABEL.get(label_id, str(label_id)),
        "score": float(probs[label_id]),
        "inference_time_ms": (t1 - t0) / 1e6
    }

# ------------------ Helpers: YouTube API ------------------
API_VIDEOS = "https://www.googleapis.com/youtube/v3/videos"
API_CHAT = "https://www.googleapis.com/youtube/v3/liveChat/messages"

def extract_video_id(url_or_id: str) -> str:
    """Terima URL atau videoId, kembalikan videoId."""
    if len(url_or_id) == 11 and " " not in url_or_id and "/" not in url_or_id:
        return url_or_id
    try:
        p = urlparse(url_or_id)
        qs = parse_qs(p.query)
        vid = qs.get("v", [None])[0]
        if not vid:
            # dukung format youtu.be/VIDEOID
            parts = p.path.strip("/").split("/")
            if parts and len(parts[-1]) == 11:
                return parts[-1]
            raise ValueError("Tidak bisa menemukan parameter v pada URL")
        return vid
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Gagal ekstrak videoId: {e}")

def get_live_chat_id(video_id: str) -> str:
    params = {"part": "liveStreamingDetails", "id": video_id, "key": YTB_API_KEY}
    r = requests.get(API_VIDEOS, params=params, timeout=10)
    r.raise_for_status()
    data = r.json()
    items = data.get("items", [])
    if not items:
        raise HTTPException(status_code=404, detail="Video tidak ditemukan atau tidak valid.")
    live = items[0].get("liveStreamingDetails", {})
    chat_id = live.get("activeLiveChatId")
    if not chat_id:
        raise HTTPException(status_code=400, detail="Live chat tidak aktif atau video tidak sedang live.")
    return chat_id

def fetch_live_messages(chat_id: str, page_token: Optional[str]):
    params = {
        "liveChatId": chat_id,
        "part": "snippet,authorDetails",
        "key": YTB_API_KEY,
    }
    if page_token:
        params["pageToken"] = page_token
    r = requests.get(API_CHAT, params=params, timeout=15)
    r.raise_for_status()
    return r.json()

# ------------------ WebSocket Manager ------------------
class ConnectionManager:
    def __init__(self):
        self.active = []
    async def connect(self, ws: WebSocket):
        await ws.accept()
        self.active.append(ws)
    def disconnect(self, ws: WebSocket):
        if ws in self.active:
            self.active.remove(ws)
    async def broadcast(self, message: str):
        for ws in list(self.active):
            try:
                await ws.send_text(message)
            except Exception:
                self.disconnect(ws)

manager = ConnectionManager()

# ------------------ Polling State ------------------
poller_thread: Optional[threading.Thread] = None
poller_stop = threading.Event()
current_video_id: Optional[str] = None

# cache untuk hindari duplikasi kirim message
RECENT_MAX = 1000
recent_ids = collections.deque(maxlen=RECENT_MAX)

# list simpan semua komentar yang sudah diambil
collected_comments = []

def poll_loop(video_id: str):
    global current_video_id, collected_comments
    try:
        chat_id = get_live_chat_id(video_id)
        asyncio.run(manager.broadcast(json.dumps({"type": "info", "msg": f"Polling dimulai untuk videoId={video_id}"})))
    except Exception as e:
        asyncio.run(manager.broadcast(json.dumps({"type": "error", "msg": str(e)})))
        return

    token = None
    while not poller_stop.is_set():
        try:
            data = fetch_live_messages(chat_id, token)
            token = data.get("nextPageToken")
            wait_ms = data.get("pollingIntervalMillis", 2000)

            for it in data.get("items", []):
                msg_id = it.get("id")
                if msg_id in recent_ids:
                    continue
                recent_ids.append(msg_id)

                snippet = it.get("snippet", {})
                author = it.get("authorDetails", {})
                text = snippet.get("displayMessage", "")
                ts = snippet.get("publishedAt")
                author_name = author.get("displayName", "unknown")

                # Inference
                result = classify_one(text)
                payload = {
                    "type": "prediction",
                    "message_id": msg_id,
                    "timestamp": ts,
                    "author": author_name,
                    "text": text,
                    "label": result["label"],
                    "score": result["score"],
                    "inference_time_ms": result["inference_time_ms"],
                }

                # Simpan ke list
                collected_comments.append(payload)

                # Debug print untuk memastikan data yang akan dikirim ke frontend
                print("Data dikirim ke frontend:", payload)

                # Broadcast ke WebSocket
                asyncio.run(manager.broadcast(json.dumps(payload)))

            time.sleep((wait_ms or 2000) / 1000.0)

        except requests.HTTPError as e:
            code = e.response.status_code if e.response is not None else "HTTPError"
            if code in (403, 429):
                asyncio.run(manager.broadcast(json.dumps({"type": "error", "msg": f"Rate limited ({code}). Backoff 10s."})))
                time.sleep(10)
            else:
                asyncio.run(manager.broadcast(json.dumps({"type": "error", "msg": f"HTTPError {code}: {e}"})))
                time.sleep(3)
        except Exception as e:
            asyncio.run(manager.broadcast(json.dumps({"type": "error", "msg": f"Exception: {e}"})))
            time.sleep(3)

# ------------------ Routes ------------------
@app.post("/start")
def start_stream(url: str = Query(..., description="URL atau Video ID YouTube")):
    global poller_thread, poller_stop, current_video_id, collected_comments
    video_id = extract_video_id(url)
    if poller_thread and poller_thread.is_alive():
        raise HTTPException(status_code=400, detail="Polling sudah berjalan")
    collected_comments = []
    poller_stop.clear()
    current_video_id = video_id
    poller_thread = threading.Thread(target=poll_loop, args=(video_id,), daemon=True)
    poller_thread.start()
    return {"status": "started", "video_id": video_id}

@app.post("/stop")
def stop_stream():
    poller_stop.set()
    return {"status": "stopping"}

@app.get("/comments")
def get_comments(limit: Optional[int] = Query(default=50, description="Jumlah komentar terakhir")):
    return {"comments": collected_comments[-limit:]}

@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await manager.connect(ws)
    await ws.send_text(json.dumps({"type": "info", "msg": "Connected to server"}))
    try:
        while True:
            await asyncio.sleep(3600)  # biar koneksi tetap hidup
    except WebSocketDisconnect:
        manager.disconnect(ws)


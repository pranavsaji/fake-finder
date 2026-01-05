# app.py

import os
import re
import json
import time
import uuid
import shutil
import subprocess
import logging
from dataclasses import dataclass
from typing import Optional, List, Dict, Any, Tuple
from pathlib import Path
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
import numpy as np
import cv2
from PIL import Image

import gradio as gr
from dotenv import dotenv_values

from faster_whisper import WhisperModel
from ddgs import DDGS
from trafilatura import fetch_url, extract as trafi_extract

from openai import OpenAI

# Optional: C2PA provenance
try:
    import c2pa  # c2pa-python
    HAS_C2PA = True
except Exception:
    HAS_C2PA = False

# ----------------------------
# Paths + .env (single source of config)
# ----------------------------
BASE_DIR = Path(__file__).resolve().parent
ENV = dotenv_values(BASE_DIR / ".env")


def env_get(key: str, default: Optional[str] = None) -> Optional[str]:
    val = ENV.get(key)
    if val is None:
        return default
    s = str(val).strip()
    return s if s else default


def env_must(key: str) -> str:
    val = env_get(key)
    if not val:
        raise RuntimeError(f"Missing {key} in .env")
    return val


def env_int(key: str, default: int) -> int:
    v = env_get(key, str(default))
    try:
        return int(str(v).strip())
    except Exception:
        return default


def env_float(key: str, default: float) -> float:
    v = env_get(key, str(default))
    try:
        return float(str(v).strip())
    except Exception:
        return default


def env_bool(key: str, default: bool) -> bool:
    v = env_get(key, "1" if default else "0")
    s = str(v).strip().lower()
    return s in {"1", "true", "yes", "on"}


# ----------------------------
# Logging
# ----------------------------
LOG_LEVEL = (env_get("LOG_LEVEL", "INFO") or "INFO").upper()
HTTPX_LOG_LEVEL = (env_get("HTTPX_LOG_LEVEL", "WARNING") or "WARNING").upper()
HF_LOG_LEVEL = (env_get("HF_LOG_LEVEL", "WARNING") or "WARNING").upper()

LOG_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
if LOG_LEVEL == "DEBUG":
    LOG_FORMAT = "%(asctime)s | %(levelname)s | %(name)s:%(lineno)d | %(message)s"

logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format=LOG_FORMAT,
)
logger = logging.getLogger("video_fact_checker")

logging.getLogger("httpx").setLevel(getattr(logging, HTTPX_LOG_LEVEL, logging.WARNING))
logging.getLogger("huggingface_hub").setLevel(getattr(logging, HF_LOG_LEVEL, logging.WARNING))

# ----------------------------
# Hugging Face Hub timeouts (avoid ReadTimeout)
# Must be set before first from_pretrained call
# ----------------------------
os.environ["HF_HUB_ETAG_TIMEOUT"] = str(env_int("HF_HUB_ETAG_TIMEOUT", 60))
os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = str(env_int("HF_HUB_DOWNLOAD_TIMEOUT", 300))
if env_bool("HF_DEBUG", False):
    os.environ["HF_DEBUG"] = "1"

from transformers import pipeline, AutoImageProcessor, AutoModelForImageClassification  # noqa: E402

# ----------------------------
# Config
# ----------------------------
WORK_DIR = Path(env_get("WORK_DIR", str(BASE_DIR / "work"))).expanduser().resolve()
WORK_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_WHISPER_MODEL = env_get("DEFAULT_WHISPER_MODEL", "base")
DEFAULT_WHISPER_COMPUTE_TYPE = env_get("DEFAULT_WHISPER_COMPUTE_TYPE", "int8")

DEFAULT_AI_IMAGE_MODEL = env_get("DEFAULT_AI_IMAGE_MODEL", "dima806/ai_vs_real_image_detection")
USER_AGENT = env_get("USER_AGENT", "Mozilla/5.0 (compatible; VideoFactChecker/1.0)")

OPENAI_API_KEY = env_must("OPENAI_API_KEY")
OPENAI_MODEL_DEFAULT = env_get("OPENAI_MODEL", "gpt-5-mini")
OPENAI_TIMEOUT_SEC = env_float("OPENAI_TIMEOUT_SEC", 60.0)

IG_ACCESS_TOKEN = env_get("IG_ACCESS_TOKEN", "")
IG_API_VERSION = env_get("IG_API_VERSION", "v22.0")

FFMPEG_LOGLEVEL = env_get("FFMPEG_LOGLEVEL", "error")
MAX_FETCH_WORKERS = env_int("MAX_FETCH_WORKERS", 6)

FRAME_EVERY_SECONDS = env_float("FRAME_EVERY_SECONDS", 2.0)
FRAME_MAX_FRAMES = env_int("FRAME_MAX_FRAMES", 16)
FRAME_MAX_SIDE = env_int("FRAME_MAX_SIDE", 512)

REQUESTS_TIMEOUT_SEC = env_float("REQUESTS_TIMEOUT_SEC", 30.0)

INSTAGRAM_RE = re.compile(r"(instagram\.com)", re.IGNORECASE)

# Search tuning
SEARCH_REGION = env_get("SEARCH_REGION", "us-en")
SEARCH_SAFESEARCH = env_get("SEARCH_SAFESEARCH", "moderate")  # on, moderate, off
SEARCH_TIMELIMIT = env_get("SEARCH_TIMELIMIT", "y")  # d, w, m, y, or empty
SEARCH_BACKENDS = env_get("SEARCH_BACKENDS", "bing,duckduckgo,wikipedia")  # avoid grokipedia noise

# Fact check tuning
MAX_CLAIMS_HARD_CAP = env_int("MAX_CLAIMS_HARD_CAP", 20)
CHECK_WORTHINESS_THRESHOLD = env_float("CHECK_WORTHINESS_THRESHOLD", 0.60)
EVIDENCE_MAX_CHARS = env_int("EVIDENCE_MAX_CHARS", 2000)

# Force CPU for HF detector (avoid MPS on Mac)
FORCE_CPU_FOR_HF = env_bool("FORCE_CPU_FOR_HF", True)


# ----------------------------
# Utilities
# ----------------------------
def _run(cmd: List[str]) -> Tuple[str, str]:
    logger.debug("Running command: %s", " ".join(cmd))
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if p.returncode != 0:
        logger.error("Command failed: %s", " ".join(cmd))
        if p.stderr.strip():
            logger.error("STDERR:\n%s", p.stderr.strip())
        raise RuntimeError(f"Command failed: {' '.join(cmd)}\n\nSTDERR:\n{p.stderr}")
    if p.stderr.strip():
        logger.debug("Command STDERR:\n%s", p.stderr.strip())
    return p.stdout, p.stderr


def safe_filename(ext: str) -> str:
    return f"{uuid.uuid4().hex}{ext}"


def download_file(url: str, out_path: str, timeout: float = 90.0) -> str:
    logger.info("Downloading: %s", url)
    with requests.get(
        url,
        stream=True,
        timeout=timeout,
        headers={"User-Agent": USER_AGENT},
    ) as r:
        r.raise_for_status()
        with open(out_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 256):
                if chunk:
                    f.write(chunk)
    logger.info("Saved: %s", out_path)
    return out_path


def is_direct_video_url(url: str) -> bool:
    lower = url.lower()
    return any(lower.endswith(x) for x in [".mp4", ".mov", ".m4v", ".webm", ".ogg"])


def human_ts(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    m = int(seconds // 60)
    s = int(seconds % 60)
    return f"{m:02d}:{s:02d}"


def ffprobe_json(path: str) -> Dict[str, Any]:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_streams",
        "-show_format",
        "-print_format",
        "json",
        path,
    ]
    out, _ = _run(cmd)
    try:
        return json.loads(out)
    except Exception:
        return {}


def ensure_mp4_h264(input_path: str) -> Tuple[str, bool]:
    """
    Gradio playback is most reliable with mp4 + H.264 + AAC.
    Returns: (playable_path, transcoded_bool)
    """
    info = ffprobe_json(input_path)
    vcodec = None
    acodec = None
    pix_fmt = None

    for s in info.get("streams", []) or []:
        if s.get("codec_type") == "video" and not vcodec:
            vcodec = s.get("codec_name")
            pix_fmt = s.get("pix_fmt")
        if s.get("codec_type") == "audio" and not acodec:
            acodec = s.get("codec_name")

    logger.debug("ffprobe: vcodec=%s acodec=%s pix_fmt=%s", vcodec, acodec, pix_fmt)

    if (vcodec == "h264") and (acodec in (None, "aac")) and (pix_fmt in (None, "yuv420p", "yuvj420p")):
        out_path = str(WORK_DIR / f"{uuid.uuid4().hex}_playable.mp4")
        shutil.copyfile(input_path, out_path)
        logger.info("Video already compatible, copied to: %s", out_path)
        return out_path, False

    out_path = str(WORK_DIR / f"{uuid.uuid4().hex}_playable.mp4")
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        FFMPEG_LOGLEVEL,
        "-i",
        input_path,
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-movflags",
        "+faststart",
        out_path,
    ]
    _run(cmd)
    logger.info("Converted to playable mp4: %s", out_path)
    return out_path, True


def extract_audio_wav(video_path: str) -> str:
    out_wav = str(WORK_DIR / f"{uuid.uuid4().hex}_audio.wav")
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        FFMPEG_LOGLEVEL,
        "-i",
        video_path,
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        out_wav,
    ]
    _run(cmd)
    logger.debug("Extracted audio wav: %s", out_wav)
    return out_wav


# ----------------------------
# Instagram Graph API (owned media only)
# ----------------------------
def instagram_get_media_url(ig_media_id: str, access_token: str) -> str:
    fields = "media_type,media_url,thumbnail_url,permalink"
    url = f"https://graph.facebook.com/{IG_API_VERSION}/{ig_media_id}"
    params = {"fields": fields, "access_token": access_token}

    logger.info("Fetching IG media via Graph API media_id=%s", ig_media_id)
    r = requests.get(url, params=params, timeout=REQUESTS_TIMEOUT_SEC, headers={"User-Agent": USER_AGENT})
    r.raise_for_status()
    data = r.json()

    media_type = data.get("media_type", "")
    media_url = data.get("media_url") or data.get("thumbnail_url")
    if not media_url:
        raise RuntimeError(f"Instagram API did not return media_url. Response: {data}")

    if media_type not in ["VIDEO", "REELS", "IGTV"]:
        raise RuntimeError(f"IG media_type is {media_type}, not a video. Provide a video media id.")

    return media_url


# ----------------------------
# yt-dlp downloader
# ----------------------------
def ytdlp_download(url: str) -> str:
    try:
        import yt_dlp
    except Exception as e:
        raise RuntimeError("yt-dlp is not installed. Run: pip install -U yt-dlp") from e

    outtmpl = str(WORK_DIR / f"{uuid.uuid4().hex}.%(ext)s")

    def _hook(d):
        status = d.get("status")
        if status == "downloading":
            logger.debug("yt-dlp downloading: %s", d.get("filename"))
        elif status == "finished":
            logger.info("yt-dlp finished: %s", d.get("filename"))

    ydl_opts = {
        "outtmpl": outtmpl,
        "format": "mp4/bestvideo+bestaudio/best",
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "progress_hooks": [_hook],
    }

    logger.info("yt-dlp download: %s", url)
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        downloaded = ydl.prepare_filename(info)

    logger.info("yt-dlp saved: %s", downloaded)
    return downloaded


def ingest_video(uploaded_path: Optional[str], url: str, ig_media_id: str, ig_access_token: str) -> str:
    """
    Returns local video filepath.
    """
    if uploaded_path:
        local = str(WORK_DIR / safe_filename(".mp4"))
        shutil.copyfile(uploaded_path, local)
        logger.info("Using uploaded video: %s", local)
        return local

    url = (url or "").strip()
    if not url:
        raise RuntimeError("Provide either an upload or a URL.")

    if INSTAGRAM_RE.search(url) and ig_media_id and ig_access_token:
        media_url = instagram_get_media_url(ig_media_id.strip(), ig_access_token.strip())
        local = str(WORK_DIR / safe_filename(".mp4"))
        return download_file(media_url, local, timeout=env_float("IG_DOWNLOAD_TIMEOUT_SEC", 120.0))

    if is_direct_video_url(url):
        local = str(WORK_DIR / safe_filename(".mp4"))
        return download_file(url, local, timeout=env_float("DIRECT_DOWNLOAD_TIMEOUT_SEC", 120.0))

    return ytdlp_download(url)


# ----------------------------
# Transcription (cached)
# ----------------------------
@dataclass
class TranscriptSegment:
    start: float
    end: float
    text: str


@lru_cache(maxsize=4)
def get_whisper_model(model_size: str, compute_type: str) -> WhisperModel:
    logger.info("Loading WhisperModel once: size=%s compute=%s", model_size, compute_type)
    return WhisperModel(model_size, device="cpu", compute_type=compute_type)


def _whisper_transcribe_wav(model: WhisperModel, wav_path: str, task: str) -> Tuple[List[TranscriptSegment], Dict[str, Any]]:
    segments_out: List[TranscriptSegment] = []
    segments, info = model.transcribe(wav_path, vad_filter=True, task=task)

    for seg in segments:
        segments_out.append(TranscriptSegment(start=float(seg.start), end=float(seg.end), text=seg.text.strip()))

    meta = {
        "language": getattr(info, "language", None),
        "language_probability": getattr(info, "language_probability", None),
        "duration_sec": getattr(info, "duration", None),
        "task": task,
    }
    return segments_out, meta


def transcribe_dual(
    video_path: str,
    model_size: str,
    compute_type: str,
) -> Tuple[List[TranscriptSegment], Dict[str, Any], List[TranscriptSegment], Dict[str, Any]]:
    """
    Returns:
      original_segments, original_meta, english_segments, english_meta
    """
    wav_path = extract_audio_wav(video_path)
    model = get_whisper_model(model_size, compute_type)

    logger.info("Transcription step (original + English)")
    t0 = time.time()

    logger.info("Whisper original transcription (task=transcribe)")
    orig_segments, orig_meta = _whisper_transcribe_wav(model, wav_path, task="transcribe")

    logger.info("Whisper English translation (task=translate)")
    en_segments, en_meta = _whisper_transcribe_wav(model, wav_path, task="translate")

    dt = time.time() - t0
    logger.info("Dual transcription done in %0.2fs, orig=%d, en=%d", dt, len(orig_segments), len(en_segments))

    try:
        os.remove(wav_path)
    except Exception:
        pass

    return orig_segments, orig_meta, en_segments, en_meta


def transcript_to_text(segments: List[TranscriptSegment]) -> str:
    return "\n".join([f"[{human_ts(s.start)}] {s.text}" for s in segments])


def transcript_to_indexed_text(segments: List[TranscriptSegment]) -> str:
    """
    Add segment ids so the LLM can reference exact places.
    """
    lines = []
    for i, s in enumerate(segments):
        lines.append(f"SEG {i} | {human_ts(s.start)} to {human_ts(s.end)} | {s.text}")
    return "\n".join(lines)


# ----------------------------
# Frame sampling + AI generated signal (cached)
# ----------------------------
def sample_frames_seek(video_path: str, every_seconds: float, max_frames: int, max_side: int) -> List[Image.Image]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError("Could not open video with OpenCV.")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    duration = (frame_count / fps) if frame_count else 0.0
    if duration <= 0:
        duration = 60.0

    ts_list = []
    t = 0.0
    while t < duration and len(ts_list) < max_frames:
        ts_list.append(t)
        t += every_seconds

    frames: List[Image.Image] = []
    for tsec in ts_list:
        cap.set(cv2.CAP_PROP_POS_MSEC, tsec * 1000.0)
        ok, frame = cap.read()
        if not ok:
            continue

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        h, w = rgb.shape[:2]
        scale = float(max_side) / float(max(h, w))
        if scale < 1.0:
            rgb = cv2.resize(rgb, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

        frames.append(Image.fromarray(rgb))

    cap.release()
    logger.debug("Sampled frames=%d", len(frames))
    return frames


@lru_cache(maxsize=2)
def get_ai_frame_detector(hf_model_name: str):
    logger.info("Loading HF detector once: %s", hf_model_name)

    processor = AutoImageProcessor.from_pretrained(hf_model_name, use_fast=True)
    model = AutoModelForImageClassification.from_pretrained(hf_model_name)

    if FORCE_CPU_FOR_HF:
        try:
            import torch
            model = model.to(torch.device("cpu"))
        except Exception:
            pass

    clf = pipeline(
        "image-classification",
        model=model,
        image_processor=processor,
        device=-1 if FORCE_CPU_FOR_HF else None,
    )
    return clf


def _looks_like_manifest_not_found(msg: str) -> bool:
    s = (msg or "").lower()
    return ("manifestnotfound" in s) or ("no jumbf" in s) or ("no c2pa" in s) or ("jumbf data found" in s)


def c2pa_provenance_check(path: str) -> Dict[str, Any]:
    """
    C2PA data is optional.
    We treat "ManifestNotFound / no JUMBF data found" as a normal absence case.
    """
    if not HAS_C2PA:
        return {"supported": False, "manifest_found": False, "note": "c2pa-python not installed."}

    try:
        reader = None
        if hasattr(c2pa, "Reader"):
            if hasattr(c2pa.Reader, "from_file"):
                reader = c2pa.Reader.from_file(path)
            else:
                reader = c2pa.Reader(path)

        if reader is None:
            return {"supported": True, "manifest_found": False, "note": "c2pa-python loaded but Reader API not available."}

        report = None
        if hasattr(reader, "json"):
            report = reader.json()
        elif hasattr(reader, "manifest"):
            report = reader.manifest()
        else:
            report = None

        if isinstance(report, str):
            try:
                report_obj = json.loads(report)
            except Exception:
                report_obj = {"raw": report}
        else:
            report_obj = report

        if not report_obj:
            return {"supported": True, "manifest_found": False}

        return {"supported": True, "manifest_found": True, "report": report_obj}

    except Exception as e:
        msg = str(e)
        if _looks_like_manifest_not_found(msg):
            return {
                "supported": True,
                "manifest_found": False,
                "note": "No C2PA Content Credentials found in this file.",
            }
        return {"supported": True, "manifest_found": False, "error": msg}


def ai_generated_score(video_path: str, hf_model_name: str) -> Dict[str, Any]:
    clf = get_ai_frame_detector(hf_model_name)

    frames = sample_frames_seek(
        video_path,
        every_seconds=FRAME_EVERY_SECONDS,
        max_frames=FRAME_MAX_FRAMES,
        max_side=FRAME_MAX_SIDE,
    )

    per_frame = []
    for i, img in enumerate(frames):
        preds = clf(img)
        best = sorted(preds, key=lambda x: x.get("score", 0), reverse=True)[0]

        fake_score = None
        for p in preds:
            label = str(p.get("label", "")).lower()
            if any(k in label for k in ["fake", "ai", "generated"]):
                fake_score = float(p.get("score", 0.0))
                break

        if fake_score is None:
            label = str(best.get("label", "")).lower()
            fake_score = float(best.get("score", 0.0)) if any(k in label for k in ["fake", "ai", "generated"]) else 0.0

        per_frame.append(
            {
                "frame_index": i,
                "fake_score": float(fake_score),
                "top_label": str(best.get("label", "")),
                "top_score": float(best.get("score", 0.0)),
            }
        )

    avg_fake = float(np.mean([x["fake_score"] for x in per_frame])) if per_frame else 0.0
    return {
        "frames_tested": len(per_frame),
        "avg_fake_score": avg_fake,
        "per_frame": per_frame,
        "note": "Frame-based heuristic signal only.",
    }


def ai_verdict_from_score(avg_fake: float, frames_tested: int) -> Tuple[str, str]:
    if frames_tested < 4:
        return "Unclear", "Too few frames were analyzed to be confident."

    if avg_fake >= 0.80:
        return "Likely AI-generated", "High average AI-likelihood across sampled frames."
    if avg_fake >= 0.55:
        return "Unclear", "Mixed signal across sampled frames."
    return "Likely not AI-generated", "Low average AI-likelihood across sampled frames."


# ----------------------------
# Web evidence retrieval
# ----------------------------
def web_search(query: str, max_results: int) -> List[Dict[str, str]]:
    """
    Restrict backends to reduce junk results (avoid grokipedia by default).
    DDGS backends and API are documented in the project README. :contentReference[oaicite:2]{index=2}
    """
    logger.debug("Web search: %s", query)

    timelimit = SEARCH_TIMELIMIT.strip() if SEARCH_TIMELIMIT else None
    backend = SEARCH_BACKENDS.strip() if SEARCH_BACKENDS else "auto"

    results = []
    with DDGS() as ddgs:
        for r in ddgs.text(
            query,
            max_results=max_results,
            region=SEARCH_REGION,
            safesearch=SEARCH_SAFESEARCH,
            timelimit=timelimit,
            backend=backend,
        ):
            results.append(
                {
                    "title": r.get("title", "") or "",
                    "url": r.get("href", "") or r.get("url", "") or "",
                    "snippet": r.get("body", "") or "",
                }
            )
    return [r for r in results if r["url"]]


@lru_cache(maxsize=256)
def fetch_and_extract_cached(url: str, max_chars: int) -> str:
    """
    Best effort extraction:
    - trafilatura fetch_url
    - if blocked or empty, return empty
    """
    downloaded = fetch_url(url)
    if not downloaded:
        return ""
    text = trafi_extract(downloaded, include_comments=False, include_tables=False)
    if not text:
        return ""
    text = re.sub(r"\s+", " ", text).strip()
    return text[:max_chars]


def build_evidence_pack(search_queries: List[str], max_results_per_query: int) -> List[Dict[str, Any]]:
    """
    Build evidence for a claim using a few focused queries, dedup URLs.
    """
    seen = set()
    hits: List[Dict[str, str]] = []
    for q in (search_queries or []):
        q = (q or "").strip()
        if not q:
            continue
        for h in web_search(q, max_results=max_results_per_query):
            if h["url"] in seen:
                continue
            seen.add(h["url"])
            hits.append(h)

    evidence: List[Dict[str, Any]] = []
    max_chars = EVIDENCE_MAX_CHARS

    def _fetch(u: str) -> str:
        try:
            return fetch_and_extract_cached(u, max_chars=max_chars)
        except Exception:
            return ""

    with ThreadPoolExecutor(max_workers=min(MAX_FETCH_WORKERS, max(1, len(hits)))) as ex:
        fut_map = {ex.submit(_fetch, h["url"]): h for h in hits}
        for fut in as_completed(fut_map):
            h = fut_map[fut]
            try:
                page_text = fut.result()
            except Exception:
                page_text = ""

            evidence.append(
                {
                    "title": h["title"],
                    "url": h["url"],
                    "snippet": h["snippet"],
                    "extracted_text": page_text,
                }
            )

    evidence.sort(key=lambda x: (x.get("url") or ""))
    return evidence


# ----------------------------
# OpenAI helpers (cached client)
# ----------------------------
@lru_cache(maxsize=1)
def get_openai_client() -> OpenAI:
    logger.info("Creating OpenAI client once")
    return OpenAI(api_key=OPENAI_API_KEY, timeout=OPENAI_TIMEOUT_SEC)


def _read_output_text(resp) -> str:
    txt = getattr(resp, "output_text", None)
    if txt:
        return txt
    try:
        return resp.output[0].content[0].text
    except Exception:
        raise RuntimeError("Could not read output_text from OpenAI response.")


def openai_json(
    client: OpenAI,
    model: str,
    instructions: str,
    user_payload: Dict[str, Any],
    schema_name: str,
    schema: Optional[Dict[str, Any]] = None,
) -> Any:
    """
    Responses API structured outputs.
    text.format can be json_schema or json_object. :contentReference[oaicite:3]{index=3}
    """
    input_text = "Return json only.\n\n" + json.dumps(user_payload, ensure_ascii=False)

    req: Dict[str, Any] = {
        "model": model,
        "instructions": (instructions.strip() + "\nReturn json only.").strip(),
        "input": input_text,
        "store": False,
    }

    if schema:
        req["text"] = {
            "format": {
                "type": "json_schema",
                "name": schema_name,
                "strict": True,
                "schema": schema,
            }
        }
    else:
        req["text"] = {"format": {"type": "json_object"}}

    logger.debug("OpenAI call model=%s", model)

    try:
        resp = client.responses.create(**req)
        txt = _read_output_text(resp)
        return json.loads(txt)
    except Exception as e:
        if schema is not None:
            logger.warning("json_schema failed, falling back to json_object. Error: %s", str(e))
            req["text"] = {"format": {"type": "json_object"}}
            resp = client.responses.create(**req)
            txt = _read_output_text(resp)
            return json.loads(txt)
        raise


# ----------------------------
# Claim selection from whole transcript (not per sentence)
# ----------------------------
def extract_checkworthy_claims_from_full_transcript(
    client: OpenAI,
    model: str,
    en_segments: List[TranscriptSegment],
    max_claims: int,
) -> List[Dict[str, Any]]:
    """
    LLM reads the whole English transcript and selects only check worthy claims.
    It must reference segment ids so we can map back to timestamps.
    """
    indexed = transcript_to_indexed_text(en_segments)

    instructions = (
        "You are a careful video fact checking assistant.\n"
        "Pick only check worthy factual claims from the transcript.\n"
        "Check worthy means: if false, it would materially mislead a viewer.\n"
        "Do not include jokes, opinions, generic cooking steps, or obvious common knowledge.\n"
        "Prefer concrete claims with numbers, dates, medical or safety advice, public events, or named entities.\n"
        "Return a compact list of unique claims.\n"
    )

    payload = {
        "max_claims": int(max_claims),
        "transcript_indexed": indexed,
        "output_language": "en",
    }

    schema = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "claims": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "claim": {"type": "string"},
                        "topic": {"type": "string"},
                        "segment_ids": {"type": "array", "items": {"type": "integer"}},
                        "check_worthiness": {"type": "number"},
                        "why_checkable": {"type": "string"},
                        "search_queries": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["claim", "topic", "segment_ids", "check_worthiness", "why_checkable", "search_queries"],
                },
            }
        },
        "required": ["claims"],
    }

    out = openai_json(client, model, instructions, payload, schema_name="claims_full", schema=schema)

    claims = out.get("claims", [])
    if not isinstance(claims, list):
        return []

    cleaned = []
    for c in claims:
        if not isinstance(c, dict):
            continue
        claim_txt = str(c.get("claim", "")).strip()
        if not claim_txt:
            continue

        try:
            cw = float(c.get("check_worthiness", 0.0))
        except Exception:
            cw = 0.0
        cw = max(0.0, min(1.0, cw))

        seg_ids = c.get("segment_ids", [])
        if not isinstance(seg_ids, list):
            seg_ids = []
        seg_ids_int = []
        for x in seg_ids:
            try:
                seg_ids_int.append(int(x))
            except Exception:
                pass
        seg_ids_int = [x for x in seg_ids_int if 0 <= x < len(en_segments)]
        if not seg_ids_int:
            seg_ids_int = [0]

        sq = c.get("search_queries", [])
        if not isinstance(sq, list):
            sq = []
        sq = [str(x).strip() for x in sq if str(x).strip()]
        if not sq:
            sq = [claim_txt]

        cleaned.append(
            {
                "claim": claim_txt,
                "topic": str(c.get("topic", "")).strip(),
                "segment_ids": seg_ids_int[:6],
                "timestamp_sec": float(en_segments[seg_ids_int[0]].start),
                "check_worthiness": cw,
                "why_checkable": str(c.get("why_checkable", "")).strip(),
                "search_queries": sq[:3],
            }
        )

    # Filter and rank
    cleaned = [c for c in cleaned if c["check_worthiness"] >= CHECK_WORTHINESS_THRESHOLD]
    cleaned.sort(key=lambda x: x["check_worthiness"], reverse=True)

    # Simple dedupe by normalized claim text
    def _norm(s: str) -> str:
        s = s.lower().strip()
        s = re.sub(r"[^a-z0-9\s]", "", s)
        s = re.sub(r"\s+", " ", s).strip()
        return s

    seen_norm = set()
    unique = []
    for c in cleaned:
        n = _norm(c["claim"])
        if not n or n in seen_norm:
            continue
        seen_norm.add(n)
        unique.append(c)
        if len(unique) >= int(max_claims):
            break

    return unique


def fact_check_claim(client: OpenAI, model: str, claim: str, evidence: List[Dict[str, Any]]) -> Dict[str, Any]:
    instructions = "You are a careful fact checker. Use only the provided evidence."

    payload = {
        "claim": claim,
        "verdict_options": ["supported", "contradicted", "misleading", "insufficient"],
        "evidence": [
            {
                "title": e.get("title", ""),
                "url": e.get("url", ""),
                "snippet": e.get("snippet", ""),
                "extracted_text": e.get("extracted_text", ""),
            }
            for e in evidence
        ],
    }

    schema = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "verdict": {"type": "string", "enum": ["supported", "contradicted", "misleading", "insufficient"]},
            "confidence": {"type": "number"},
            "explanation": {"type": "string"},
            "citations": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {"url": {"type": "string"}, "reason": {"type": "string"}},
                    "required": ["url", "reason"],
                },
            },
        },
        "required": ["verdict", "confidence", "explanation", "citations"],
    }

    out = openai_json(client, model, instructions, payload, schema_name="fact_check", schema=schema)

    verdict = str(out.get("verdict", "insufficient")).lower().strip()
    if verdict not in {"supported", "contradicted", "misleading", "insufficient"}:
        verdict = "insufficient"

    try:
        conf = float(out.get("confidence", 0.0))
    except Exception:
        conf = 0.0
    conf = max(0.0, min(1.0, conf))

    citations = out.get("citations", [])
    if not isinstance(citations, list):
        citations = []

    return {
        "verdict": verdict,
        "confidence": conf,
        "explanation": str(out.get("explanation", "")).strip(),
        "citations": citations,
    }


def compute_overall_factuality(checked: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Deterministic overall score.
    """
    if not checked:
        return {
            "label": "Insufficient",
            "score": 0.0,
            "explanation": "No claims were checked.",
            "counts": {"supported": 0, "misleading": 0, "contradicted": 0, "insufficient": 0},
        }

    weights = {
        "supported": 1.0,
        "misleading": -0.5,
        "contradicted": -1.0,
        "insufficient": 0.0,
    }

    counts = {"supported": 0, "misleading": 0, "contradicted": 0, "insufficient": 0}
    num = 0.0
    den = 0.0

    for c in checked:
        v = str(c.get("verdict", "insufficient")).lower().strip()
        if v not in counts:
            v = "insufficient"
        counts[v] += 1

        conf = float(c.get("confidence", 0.0) or 0.0)
        conf = max(0.0, min(1.0, conf))

        importance = float(c.get("check_worthiness", 0.75) or 0.75)
        importance = max(0.1, min(1.0, importance))

        w = importance * max(0.25, conf)
        den += w
        num += w * weights[v]

    score = (num / den) if den > 0 else 0.0

    if score >= 0.50 and counts["contradicted"] == 0:
        label = "Mostly accurate"
    elif score <= -0.25 and (counts["contradicted"] + counts["misleading"] >= 1):
        label = "Mostly inaccurate"
    elif counts["supported"] == 0 and (counts["misleading"] + counts["contradicted"] == 0):
        label = "Insufficient"
    else:
        label = "Mixed"

    return {
        "label": label,
        "score": float(score),
        "explanation": "Weighted by confidence and claim check worthiness.",
        "counts": counts,
    }


def llm_overall_summary(
    client: OpenAI,
    model: str,
    overall: Dict[str, Any],
    checked: List[Dict[str, Any]],
) -> Dict[str, Any]:
    instructions = (
        "Write a short overall factuality summary for the whole video.\n"
        "Base it only on the claim verdicts provided.\n"
        "Be conservative: if many are insufficient, say so.\n"
    )

    payload = {
        "overall_numeric": overall,
        "claims_checked": checked,
    }

    schema = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "overall_label": {"type": "string"},
            "summary": {"type": "string"},
            "top_issues": {"type": "array", "items": {"type": "string"}},
            "what_to_verify_next": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["overall_label", "summary", "top_issues", "what_to_verify_next"],
    }

    out = openai_json(client, model, instructions, payload, schema_name="overall_summary", schema=schema)

    return {
        "overall_label": str(out.get("overall_label", "")).strip() or overall.get("label", "Mixed"),
        "summary": str(out.get("summary", "")).strip(),
        "top_issues": out.get("top_issues", []) if isinstance(out.get("top_issues", []), list) else [],
        "what_to_verify_next": out.get("what_to_verify_next", []) if isinstance(out.get("what_to_verify_next", []), list) else [],
    }


# ----------------------------
# Main pipeline
# ----------------------------
def run_pipeline(
    video_local_path: str,
    whisper_model: str,
    whisper_compute: str,
    openai_model: str,
    hf_ai_model: str,
    max_claims: int,
    evidence_results: int,
) -> Dict[str, Any]:
    logger.info("Pipeline start")
    t0 = time.time()

    logger.info("C2PA provenance check on original input")
    provenance_original = c2pa_provenance_check(video_local_path)

    playable, transcoded = ensure_mp4_h264(video_local_path)

    provenance_playable = None
    if not transcoded:
        logger.info("C2PA provenance check on playable copy (copied, not transcoded)")
        provenance_playable = c2pa_provenance_check(playable)

    logger.info("AI generated signal step (frames)")
    ai_sig = ai_generated_score(playable, hf_ai_model)

    # Dual transcript
    orig_segments, orig_meta, en_segments, en_meta = transcribe_dual(playable, whisper_model, whisper_compute)
    transcript_original_text = transcript_to_text(orig_segments)
    transcript_english_text = transcript_to_text(en_segments)

    # Claim selection from whole English transcript
    logger.info("Claim selection step (whole English transcript)")
    client = get_openai_client()
    selected_claims = extract_checkworthy_claims_from_full_transcript(
        client=client,
        model=openai_model,
        en_segments=en_segments,
        max_claims=max(1, int(max_claims)),
    )

    checked = []
    for i, c in enumerate(selected_claims, start=1):
        claim_txt = c["claim"]
        logger.info("Fact check %d/%d: %s", i, len(selected_claims), claim_txt[:140])

        evidence = build_evidence_pack(
            search_queries=c.get("search_queries", [claim_txt]),
            max_results_per_query=max(1, int(evidence_results)),
        )
        verdict = fact_check_claim(client, openai_model, claim_txt, evidence)

        checked.append(
            {
                "timestamp": human_ts(c.get("timestamp_sec", 0.0)),
                "claim": claim_txt,
                "topic": c.get("topic", ""),
                "check_worthiness": float(c.get("check_worthiness", 0.0) or 0.0),
                "verdict": verdict["verdict"],
                "confidence": verdict["confidence"],
                "explanation": verdict["explanation"],
                "sources": [
                    x.get("url")
                    for x in verdict.get("citations", [])
                    if isinstance(x, dict) and x.get("url")
                ],
            }
        )

    overall_numeric = compute_overall_factuality(checked)
    overall_llm = llm_overall_summary(client, openai_model, overall_numeric, checked)

    dt = time.time() - t0
    logger.info("Pipeline done in %0.2fs", dt)

    return {
        "video_original_path": video_local_path,
        "video_playable_path": playable,
        "playable_transcoded": transcoded,
        "provenance": {
            "original": provenance_original,
            "playable": provenance_playable,
        },
        "ai_generated_signal": ai_sig,
        "transcript": {
            "original": {
                "whisper_meta": orig_meta,
                "segments": [{"start": s.start, "end": s.end, "text": s.text} for s in orig_segments],
                "text": transcript_original_text,
            },
            "english": {
                "whisper_meta": en_meta,
                "segments": [{"start": s.start, "end": s.end, "text": s.text} for s in en_segments],
                "text": transcript_english_text,
            },
        },
        "claim_selection": {
            "method": "whole_transcript_llm_selection",
            "threshold": CHECK_WORTHINESS_THRESHOLD,
            "selected_count": len(selected_claims),
        },
        "fact_checks": checked,
        "overall_factuality": {
            "numeric": overall_numeric,
            "summary": overall_llm,
        },
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": dt,
    }


# ----------------------------
# Gradio UI helpers
# ----------------------------
def _gradio_video_path(uploaded) -> Optional[str]:
    if not uploaded:
        return None
    if isinstance(uploaded, str):
        return uploaded
    if isinstance(uploaded, dict):
        return uploaded.get("path")
    try:
        return getattr(uploaded, "path", None)
    except Exception:
        return None


def _format_provenance_line(p: Dict[str, Any], label: str) -> str:
    if not isinstance(p, dict):
        return f"{label}: Unknown"
    if p.get("supported") is False:
        return f"{label}: Not available ({p.get('note', 'c2pa-python not installed')})"
    if p.get("manifest_found"):
        return f"{label}: Content Credentials found"
    if p.get("error"):
        return f"{label}: Error reading credentials ({p.get('error')})"
    note = p.get("note")
    if note:
        return f"{label}: {note}"
    return f"{label}: No Content Credentials found"


def _summarize_report_for_ui(report: Dict[str, Any]) -> Tuple[str, str, str, List[List[str]], List[List[str]], str, str, str]:
    """
    Returns:
      ai_summary_md,
      overall_md,
      transcript_original_text,
      transcript_english_text,
      fact_rows,
      frame_rows,
      provenance_json_str,
      status_text
    """
    ai_sig = report.get("ai_generated_signal", {}) or {}
    avg_fake = float(ai_sig.get("avg_fake_score", 0.0) or 0.0)
    frames_tested = int(ai_sig.get("frames_tested", 0) or 0)

    verdict_label, verdict_reason = ai_verdict_from_score(avg_fake, frames_tested)

    prov = report.get("provenance", {}) or {}
    prov_orig = prov.get("original") or {}
    prov_play = prov.get("playable") or {}

    transcoded = bool(report.get("playable_transcoded"))
    trans_line = "Playable file was transcoded (metadata can be lost)." if transcoded else "Playable file was copied (no transcode)."

    prov_lines = [
        _format_provenance_line(prov_orig, "C2PA on original"),
    ]
    if prov_play:
        prov_lines.append(_format_provenance_line(prov_play, "C2PA on playable"))

    ai_summary_md = "\n".join(
        [
            f"## AI generation verdict: {verdict_label}",
            f"- Reason: {verdict_reason}",
            f"- Frames tested: {frames_tested}",
            f"- Average AI-likelihood score: {avg_fake:.3f}",
            f"- {trans_line}",
            "",
            "## Provenance (C2PA Content Credentials)",
            *(f"- {x}" for x in prov_lines),
            "",
            "Notes:",
            "- Frame-based detection is a heuristic and can be wrong.",
            "- C2PA credentials are strong when present. If absent, it does not prove the content is real.",
        ]
    ).strip()

    overall = (report.get("overall_factuality", {}) or {}).get("numeric", {}) or {}
    overall_sum = (report.get("overall_factuality", {}) or {}).get("summary", {}) or {}
    counts = overall.get("counts", {}) or {}
    overall_md = "\n".join(
        [
            "## Overall factuality",
            f"- Label: {overall_sum.get('overall_label') or overall.get('label', 'Mixed')}",
            f"- Score: {float(overall.get('score', 0.0) or 0.0):.3f}",
            f"- Counts: supported={counts.get('supported', 0)}, misleading={counts.get('misleading', 0)}, contradicted={counts.get('contradicted', 0)}, insufficient={counts.get('insufficient', 0)}",
            "",
            (overall_sum.get("summary") or "").strip(),
        ]
    ).strip()

    t = report.get("transcript", {}) or {}
    transcript_original_text = ((t.get("original", {}) or {}).get("text", "")) or ""
    transcript_english_text = ((t.get("english", {}) or {}).get("text", "")) or ""

    fact_rows: List[List[str]] = []
    for fc in report.get("fact_checks", []) or []:
        sources = "\n".join((fc.get("sources") or [])[:6])
        fact_rows.append(
            [
                str(fc.get("timestamp", "")),
                str(fc.get("verdict", "")),
                f"{float(fc.get('confidence', 0.0) or 0.0):.2f}",
                f"{float(fc.get('check_worthiness', 0.0) or 0.0):.2f}",
                str(fc.get("claim", "")),
                str(fc.get("explanation", "")),
                sources,
            ]
        )

    frame_rows: List[List[str]] = []
    for fr in (ai_sig.get("per_frame") or []):
        frame_rows.append(
            [
                str(fr.get("frame_index", "")),
                f"{float(fr.get('fake_score', 0.0) or 0.0):.3f}",
                str(fr.get("top_label", "")),
                f"{float(fr.get('top_score', 0.0) or 0.0):.3f}",
            ]
        )

    provenance_json_str = json.dumps(prov, ensure_ascii=False, indent=2)
    status_text = f"Done in {float(report.get('elapsed_sec', 0.0) or 0.0):.2f}s"

    return ai_summary_md, overall_md, transcript_original_text, transcript_english_text, fact_rows, frame_rows, provenance_json_str, status_text


def ui_ingest_and_analyze(
    uploaded,
    url,
    ig_media_id,
    ig_access_token,
    auto_analyze,
    whisper_model,
    whisper_compute,
    openai_model,
    hf_model,
    max_claims,
    evidence_results,
):
    try:
        uploaded_path = _gradio_video_path(uploaded)
        url_s = (url or "").strip()

        if not uploaded_path and not url_s:
            return None, "Upload a video or paste a URL.", "", "", "", [], [], "", None, "Waiting for input..."

        logger.info("Ingest step start")
        local = ingest_video(uploaded_path, url_s, (ig_media_id or "").strip(), (ig_access_token or "").strip())

        logger.info("Analyze step start")
        report = run_pipeline(
            video_local_path=local,
            whisper_model=str(whisper_model),
            whisper_compute=str(whisper_compute),
            openai_model=str(openai_model),
            hf_ai_model=str(hf_model),
            max_claims=int(max_claims),
            evidence_results=int(evidence_results),
        )

        ai_md, overall_md, t_orig, t_en, fact_rows, frame_rows, prov_json, status_text = _summarize_report_for_ui(report)

        out_json = str(WORK_DIR / f"{uuid.uuid4().hex}_report.json")
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)

        return (
            report["video_playable_path"],
            "Loaded and analyzed.",
            ai_md,
            overall_md,
            t_orig,
            t_en,
            fact_rows,
            frame_rows,
            prov_json,
            out_json,
            status_text + f" | Report saved: {out_json}",
        )

    except Exception:
        logger.exception("UI ingest+analyze error")
        return None, "Error", "", "", "", "", [], [], "", None, "Error while analyzing. Check terminal logs."


# ----------------------------
# Gradio UI
# ----------------------------
with gr.Blocks(title="Video Fact Checker + AI Video Signal") as demo:
    gr.Markdown(
        "# Video Fact Checker + AI Signal\n"
        "Upload a video or paste a link. The app will analyze it and show:\n"
        "- AI-generation likelihood (frame heuristic)\n"
        "- C2PA Content Credentials status (strong signal when present)\n"
        "- Transcript (original and English)\n"
        "- Only check worthy claims fact checked\n"
        "- Overall factuality summary"
    )

    with gr.Row():
        with gr.Column(scale=4):
            video_in = gr.Video(label="Upload video", sources=["upload"])
            url_in = gr.Textbox(label="Video URL (YouTube, direct mp4, etc)", placeholder="https://...")

            with gr.Accordion("Instagram (owned media only)", open=False):
                ig_media_id = gr.Textbox(label="IG Media ID (optional)")
                ig_access_token = gr.Textbox(label="IG Access Token (optional)", type="password", value=IG_ACCESS_TOKEN)

            auto_analyze = gr.Checkbox(value=True, label="Auto analyze on upload or URL submit")

            run_btn = gr.Button("Run analysis", variant="primary")
            load_status = gr.Textbox(label="Status", interactive=False)

            with gr.Accordion("Advanced settings", open=False):
                whisper_model = gr.Dropdown(
                    choices=["tiny", "base", "small", "medium"],
                    value=DEFAULT_WHISPER_MODEL,
                    label="Whisper model (CPU)",
                )
                whisper_compute = gr.Dropdown(
                    choices=["int8", "int8_float16", "float16", "float32"],
                    value=DEFAULT_WHISPER_COMPUTE_TYPE,
                    label="Whisper compute type",
                )

                openai_model = gr.Textbox(label="OpenAI model (claim select + fact check)", value=OPENAI_MODEL_DEFAULT)
                hf_model = gr.Textbox(label="Hugging Face AI detector model", value=DEFAULT_AI_IMAGE_MODEL)

                max_claims = gr.Slider(1, 20, value=8, step=1, label="Max claims to check")
                evidence_results = gr.Slider(1, 8, value=4, step=1, label="Evidence results per query")

        with gr.Column(scale=6):
            video_out = gr.Video(label="Preview (playable mp4)")
            ai_md = gr.Markdown()
            overall_md = gr.Markdown()

            with gr.Tabs():
                with gr.Tab("Transcript (original language)"):
                    transcript_orig_out = gr.Textbox(label="Original transcript", lines=12)
                with gr.Tab("Transcript (English)"):
                    transcript_en_out = gr.Textbox(label="English transcript", lines=12)

            with gr.Accordion("Fact check results", open=True):
                results_table = gr.Dataframe(
                    headers=["timestamp", "verdict", "confidence", "worth", "claim", "explanation", "sources"],
                    datatype=["str", "str", "str", "str", "str", "str", "str"],
                    row_count=10,
                    column_count=7,
                    wrap=True,
                    label="Claims and verdicts",
                )

            with gr.Accordion("Frame-level AI detector output", open=False):
                frames_table = gr.Dataframe(
                    headers=["frame_index", "fake_score", "top_label", "top_score"],
                    datatype=["str", "str", "str", "str"],
                    row_count=16,
                    column_count=4,
                    wrap=True,
                    label="Per-frame predictions",
                )

            with gr.Accordion("C2PA raw details", open=False):
                provenance_json = gr.Textbox(label="Provenance JSON", lines=10)

            report_file = gr.File(label="Download JSON report")
            final_status = gr.Textbox(label="Run summary", interactive=False)

    def _maybe_autorun_on_upload(
        uploaded, url, ig_media_id, ig_access_token, auto_analyze,
        whisper_model, whisper_compute, openai_model, hf_model, max_claims, evidence_results
    ):
        if not auto_analyze:
            return None, "Loaded. Auto analyze is off.", "", "", "", "", [], [], "", None, "Ready (click Run analysis)."
        return ui_ingest_and_analyze(
            uploaded, url, ig_media_id, ig_access_token, auto_analyze,
            whisper_model, whisper_compute, openai_model, hf_model, max_claims, evidence_results
        )

    video_in.change(
        fn=_maybe_autorun_on_upload,
        inputs=[video_in, url_in, ig_media_id, ig_access_token, auto_analyze,
                whisper_model, whisper_compute, openai_model, hf_model, max_claims, evidence_results],
        outputs=[video_out, load_status, ai_md, overall_md, transcript_orig_out, transcript_en_out,
                 results_table, frames_table, provenance_json, report_file, final_status],
    )

    url_in.submit(
        fn=_maybe_autorun_on_upload,
        inputs=[video_in, url_in, ig_media_id, ig_access_token, auto_analyze,
                whisper_model, whisper_compute, openai_model, hf_model, max_claims, evidence_results],
        outputs=[video_out, load_status, ai_md, overall_md, transcript_orig_out, transcript_en_out,
                 results_table, frames_table, provenance_json, report_file, final_status],
    )

    run_btn.click(
        fn=ui_ingest_and_analyze,
        inputs=[video_in, url_in, ig_media_id, ig_access_token, auto_analyze,
                whisper_model, whisper_compute, openai_model, hf_model, max_claims, evidence_results],
        outputs=[video_out, load_status, ai_md, overall_md, transcript_orig_out, transcript_en_out,
                 results_table, frames_table, provenance_json, report_file, final_status],
    )

if __name__ == "__main__":
    demo.launch(
        server_name=env_get("SERVER_NAME", "0.0.0.0"),
        server_port=int(env_get("PORT", "7877") or "7877"),
        share=env_bool("GRADIO_SHARE", False),
    )

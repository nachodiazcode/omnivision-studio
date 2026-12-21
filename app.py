import asyncio
import base64
import hashlib
import hmac
import io
import json
import logging
import os
import re
import secrets
import shutil
import subprocess
import tempfile
import threading
import time
import unicodedata
import uuid
from pathlib import Path
from typing import Any, Dict, Literal, Optional
from urllib.parse import parse_qs, quote, urlparse

import httpx
import jwt
import numpy as np
import soundfile as sf
import torch
from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from mutagen.id3 import APIC, ID3, TALB, TIT2, TPE1, USLT, ID3NoHeaderError
from mutagen.mp4 import MP4, MP4Cover
from PIL import Image
from pydantic import BaseModel, Field

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ["PATH"] = f"/opt/homebrew/bin:/usr/local/bin:{os.environ.get('PATH', '')}"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("omnivision-studio")

APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"
DOWNLOAD_DIR = Path(os.getenv("OMNIVISION_DOWNLOAD_DIR", str(APP_DIR / "downloads"))).resolve()
AUTH_DATA_DIR = Path(os.getenv("OMNIVISION_AUTH_DIR", str(APP_DIR / "data"))).resolve()
STEM_CACHE_DIR = Path(os.getenv("OMNIVISION_STEM_CACHE_DIR", "/tmp/omnivision_stems_cache")).resolve()
MAX_CACHED_SONGS = int(os.getenv("OMNIVISION_MAX_CACHED_SONGS", "8"))

DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)
AUTH_DATA_DIR.mkdir(parents=True, exist_ok=True)
STEM_CACHE_DIR.mkdir(parents=True, exist_ok=True)

JWT_ALGORITHM = "HS256"
JWT_EXPIRE_SECONDS = int(os.getenv("OMNIVISION_JWT_EXPIRE_SECONDS", str(60 * 60 * 24 * 7)))
JWT_COOKIE_NAME = "omnivision_token"
USERNAME_RE = re.compile(r"^[A-Za-z0-9._@-]{3,40}$")
_auth_lock = threading.Lock()

YOUTUBE_HOSTS = {
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "music.youtube.com",
    "youtu.be",
    "www.youtu.be",
}
VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
MEDIA_EXTENSIONS = {".m4a", ".wav", ".mp3", ".mp4"}
AUDIO_EXTENSIONS = {".m4a", ".wav", ".mp3"}
ARTWORK_MEDIA_NAMES = {"cover.mp4", "cover.webm"}

COMPILATION_KEYWORDS = (
    "grandes exitos",
    "greatest hits",
    "best of",
    "lo mejor",
    "esenciales",
    "antologia",
    "unplugged",
    "en vivo",
    "live",
    "hits",
    "collection",
    "essentials",
    "exitos",
    "acustico",
    "box set",
    "recopilacion",
    "viajando",
    "tributo",
    "karaoke",
)

app = FastAPI(title="OmniVision Studio", version="2.4.0")
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$|^https://[a-zA-Z0-9-]+\.netlify\.app$",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["Content-Disposition"],
)


@app.middleware("http")
async def add_private_network_access_header(request, call_next):
    response = await call_next(request)
    response.headers["Access-Control-Allow-Private-Network"] = "true"
    return response


jobs: Dict[str, Dict[str, Any]] = {}
_demucs_lock = threading.Lock()
_demucs_model = None
_demucs_device: Optional[str] = None
_job_semaphore = asyncio.Semaphore(2)

MODE_LABELS = {
    "original": ("Original", ""),
    "guitar_backing": ("Guitar Backing Track", " (Guitar Backing Track - Sin Guitarra)"),
    "instrumental_no_guitar": (
        "Backing Track Sin Guitarra ni Voz",
        " (Backing Track - Sin Guitarra ni Voz)",
    ),
    "solo_guitar": ("Solo Guitarra", " (Solo Guitarra)"),
    "solo_vocals": ("Solo Voz", " (Solo Voz)"),
}


class InfoRequest(BaseModel):
    url: str = Field(..., min_length=5, max_length=2048)


class LyricsRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=300)
    artist: Optional[str] = ""


class ConvertRequest(BaseModel):
    url: str = Field(..., min_length=5, max_length=2048)
    format_type: Literal["m4a", "wav", "mp3", "mp4"] = "m4a"
    mode: Literal[
        "original",
        "guitar_backing",
        "instrumental_no_guitar",
        "solo_guitar",
        "solo_vocals",
    ] = "original"
    quality: Optional[str] = "ultra"
    custom_lyrics: Optional[str] = None
    custom_title: Optional[str] = None
    custom_artist: Optional[str] = None
    custom_album: Optional[str] = None


class RefreshArtRequest(BaseModel):
    artist_folder: str = Field(..., min_length=1, max_length=200)
    album_folder: Optional[str] = Field(default=None, max_length=200)
    song_folder: Optional[str] = Field(default=None, max_length=200)


class UploadArtRequest(BaseModel):
    artist_folder: str = Field(..., min_length=1, max_length=200)
    album_folder: Optional[str] = Field(default=None, max_length=200)
    song_folder: Optional[str] = Field(default=None, max_length=200)
    image_data_url: str = Field(..., min_length=20, max_length=35_000_000)


class RegisterRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=40)
    password: str = Field(..., min_length=6, max_length=128)
    display_name: Optional[str] = Field(default=None, max_length=60)


class LoginRequest(BaseModel):
    username: str = Field(..., min_length=1, max_length=60)
    password: str = Field(..., min_length=1, max_length=128)


class FavoriteToggleRequest(BaseModel):
    rel_path: str = Field(..., min_length=1, max_length=500)


def get_jwt_secret() -> str:
    env_secret = os.getenv("OMNIVISION_JWT_SECRET")
    if env_secret and len(env_secret.strip()) >= 16:
        return env_secret.strip()
    AUTH_DATA_DIR.mkdir(parents=True, exist_ok=True)
    secret_path = AUTH_DATA_DIR / "jwt_secret.key"
    with _auth_lock:
        if secret_path.exists():
            val = secret_path.read_text(encoding="utf-8").strip()
            if len(val) >= 32:
                return val
        new_secret = secrets.token_hex(32)
        secret_path.write_text(new_secret, encoding="utf-8")
        try:
            os.chmod(secret_path, 0o600)
        except OSError:
            pass
        return new_secret


def _users_file() -> Path:
    AUTH_DATA_DIR.mkdir(parents=True, exist_ok=True)
    return AUTH_DATA_DIR / "users.json"


def load_users() -> list[dict]:
    uf = _users_file()
    if not uf.exists():
        return []
    try:
        data = json.loads(uf.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def save_users(users: list[dict]) -> None:
    uf = _users_file()
    tmp = uf.with_suffix(".tmp")
    tmp.write_text(json.dumps(users, ensure_ascii=False, indent=2), encoding="utf-8")
    try:
        os.chmod(tmp, 0o600)
    except OSError:
        pass
    tmp.replace(uf)


def hash_password(password: str, salt_hex: Optional[str] = None) -> tuple[str, str]:
    salt = bytes.fromhex(salt_hex) if salt_hex else secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 310_000)
    return dk.hex(), salt.hex()


def verify_password(password: str, stored_hash: str, salt_hex: str) -> bool:
    computed, _ = hash_password(password, salt_hex)
    return hmac.compare_digest(computed, stored_hash)


def public_user(u: dict) -> dict:
    return {
        "id": u["id"],
        "username": u["username"],
        "display_name": u.get("display_name") or u["username"],
        "is_owner": bool(u.get("is_owner", False)),
    }


def create_access_token(user: dict) -> str:
    now = int(time.time())
    payload = {
        "sub": user["id"],
        "username": user["username"],
        "iat": now,
        "exp": now + JWT_EXPIRE_SECONDS,
    }
    return jwt.encode(payload, get_jwt_secret(), algorithm=JWT_ALGORITHM)


def extract_token_from_request(request: Request) -> Optional[str]:
    auth_header = request.headers.get("authorization") or ""
    if auth_header.lower().startswith("bearer "):
        tok = auth_header[7:].strip()
        if tok:
            return tok
    cookie_tok = request.cookies.get(JWT_COOKIE_NAME)
    if cookie_tok:
        return cookie_tok.strip()
    return None


def decode_user_from_token(token: Optional[str]) -> Optional[dict]:
    if not token:
        return None
    try:
        payload = jwt.decode(token, get_jwt_secret(), algorithms=[JWT_ALGORITHM])
    except jwt.PyJWTError:
        return None
    user_id = payload.get("sub")
    if not user_id:
        return None
    for u in load_users():
        if u.get("id") == user_id:
            return u
    return None


def get_current_user(request: Request) -> dict:
    user = decode_user_from_token(extract_token_from_request(request))
    if not user:
        raise HTTPException(
            status_code=401,
            detail="Sesión requerida. Inicia sesión para acceder a tu biblioteca privada.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return user


def get_user_download_dir(user: Optional[dict]) -> Path:
    """Owner uses the main DOWNLOAD_DIR; additional accounts get completely isolated vaults."""
    if not user or user.get("is_owner", True):
        DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)
        return DOWNLOAD_DIR
    vault = (DOWNLOAD_DIR / "_users" / user["id"]).resolve()
    vault.mkdir(parents=True, exist_ok=True)
    return vault


def set_auth_cookie(response: Response, token: str) -> None:
    response.set_cookie(
        key=JWT_COOKIE_NAME,
        value=token,
        max_age=JWT_EXPIRE_SECONDS,
        httponly=True,
        samesite="lax",
        path="/",
    )


def get_ytdlp_bin() -> str:
    venv_bin = Path(os.sys.executable).parent / "yt-dlp"
    if venv_bin.exists():
        return str(venv_bin)
    found = shutil.which("yt-dlp")
    if found:
        return found
    raise RuntimeError("No se encontró yt-dlp instalado en el entorno.")


def extract_youtube_video_id(raw_url: str) -> Optional[str]:
    text = (raw_url or "").strip()
    if not text:
        return None
    if VIDEO_ID_RE.match(text):
        return text
    try:
        parsed = urlparse(text)
    except ValueError:
        return None
    if parsed.scheme not in ("http", "https"):
        return None
    host = (parsed.hostname or "").lower()
    if host not in YOUTUBE_HOSTS:
        return None

    parts = [p for p in parsed.path.split("/") if p]
    candidate = None
    if host in ("youtu.be", "www.youtu.be") and parts:
        candidate = parts[0]
    elif parsed.path == "/watch":
        candidate = parse_qs(parsed.query).get("v", [None])[0]
    elif len(parts) >= 2 and parts[0] in ("shorts", "embed", "live", "v"):
        candidate = parts[1]

    if candidate and VIDEO_ID_RE.match(candidate):
        return candidate
    return None


def strip_accents(text: str) -> str:
    return "".join(
        ch for ch in unicodedata.normalize("NFKD", text or "") if not unicodedata.combining(ch)
    )


def norm_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", strip_accents(text or "").lower()).strip()


def clean_channel_name(raw_channel: str) -> str:
    ch = re.sub(r"\s*-\s*Topic$", "", raw_channel or "", flags=re.IGNORECASE).strip()
    ch = re.sub(r"\s*Official\s*Artist\s*Channel$", "", ch, flags=re.IGNORECASE).strip()
    ch = re.sub(r"VEVO$", "", ch, flags=re.IGNORECASE).strip()
    return ch or "Desconocido"


def clean_song_title(raw_title: str) -> str:
    title = re.sub(
        r"\s*[\(\[]\s*(official\s*(music\s*)?video|official\s*audio|lyric\s*video|lyrics?|4k\s*remaster|hd|hq|remastered(\s*\d{4})?|audio|video\s*oficial|letra|en\s*vivo|live)\s*[\)\]]",
        "",
        raw_title or "",
        flags=re.IGNORECASE,
    )
    return re.sub(r"\s+", " ", title).strip() or (raw_title or "").strip()


def clean_album_name(raw_album: str) -> str:
    alb = re.sub(r"\s*-\s*(Single|EP)$", "", raw_album or "", flags=re.IGNORECASE).strip()
    alb = re.sub(r"\s*[\(\[]\s*(Remastered(\s*\d{4})?|Deluxe(\s*Edition)?|Expanded(\s*Edition)?)\s*[\)\]]", "", alb, flags=re.IGNORECASE).strip()
    return alb or (raw_album or "").strip()


def parse_clean_artist_title(raw_title: str, raw_channel: str) -> tuple[str, str]:
    cleaned_full = clean_song_title(raw_title)
    cleaned_channel = clean_channel_name(raw_channel)

    match = re.match(r"^(.+?)\s+[-–—]\s+(.+)$", cleaned_full)
    if match:
        artist_part = match.group(1).strip()
        title_part = clean_song_title(match.group(2).strip())
        if artist_part and title_part:
            return artist_part, title_part

    return cleaned_channel, cleaned_full or "Sin título"


def sanitize_filename(name: str, max_len: int = 120) -> str:
    cleaned = re.sub(r'[\\/:*?"<>|#%]+', " ", name or "")
    cleaned = re.sub(r"[\x00-\x1f\x7f]+", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ._-")
    return (cleaned[:max_len].strip(" ._-")) or "omnivision-track"


def encode_rel_path(rel_path: str) -> str:
    return "/".join(quote(part, safe="") for part in Path(rel_path).parts)


def safe_resolve_under(root: Path, rel_path: str) -> Path:
    if not rel_path or "\\" in rel_path or rel_path.startswith("/"):
        raise HTTPException(status_code=400, detail="Ruta inválida.")
    parts = Path(rel_path).parts
    if not parts or any(p in ("..", ".", "") for p in parts):
        raise HTTPException(status_code=400, detail="Ruta inválida.")
    resolved_root = root.resolve()
    target = (resolved_root / rel_path).resolve()
    if target != resolved_root and resolved_root not in target.parents:
        raise HTTPException(status_code=400, detail="Ruta fuera de la biblioteca.")
    return target


def format_duration(seconds: Optional[float]) -> str:
    if not seconds or seconds <= 0:
        return "--:--"
    total = int(round(seconds))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def format_views(count: Optional[int]) -> str:
    if count is None:
        return "—"
    return f"{int(count):,}".replace(",", ".")


def detect_track_type(filename: str) -> tuple[str, str]:
    low = filename.lower()
    if "sin guitarra ni voz" in low:
        return "instrumental_no_guitar", "Sin Guitarra ni Voz"
    if "sin guitarra" in low or "guitar backing track" in low:
        return "guitar_backing", "Sin Guitarra"
    if "solo guitarra" in low:
        return "solo_guitar", "Solo Guitarra"
    if "solo voz" in low:
        return "solo_vocals", "Solo Voz"
    if low.endswith(".mp4"):
        return "video", "Video MP4"
    return "original", "Original"


def to_square_jpeg(raw_bytes: bytes, max_size: int = 1000, portrait: bool = False) -> Optional[bytes]:
    try:
        img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        w, h = img.size
        if w < 180 or h < 150:
            return None
        side = min(w, h)
        left = (w - side) // 2
        top = int((h - side) * 0.18) if portrait and h > w else (h - side) // 2
        img = img.crop((left, top, left + side, top + side))
        if side > max_size:
            img = img.resize((max_size, max_size), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=92, optimize=True)
        return buf.getvalue()
    except Exception:
        return None


def fetch_wikipedia_artist_photo(artist: str) -> tuple[Optional[bytes], Optional[str]]:
    clean_a = clean_channel_name(artist)
    target_norm = norm_key(clean_a)
    if not target_norm:
        return None, None

    headers = {"User-Agent": "OmniVisionStudio/2.3 (local music studio)"}
    skip_words = ("(album)", "(álbum)", "(cancion)", "(canción)", "(song)", "(discografia)", "(discografía)", "(disambiguation)")
    music_hints = ("cantante", "musico", "músico", "banda", "grupo", "rock", "guitarrista", "compositor", "singer", "musician", "band", "guitarist", "songwriter", "rapper")

    with httpx.Client(timeout=8.0, follow_redirects=True, headers=headers) as client:
        for lang, suffix in (("es", "musica"), ("en", "musician band")):
            try:
                resp = client.get(
                    f"https://{lang}.wikipedia.org/w/api.php",
                    params={
                        "action": "query",
                        "generator": "search",
                        "gsrsearch": f"{clean_a} {suffix}",
                        "gsrlimit": 5,
                        "prop": "pageimages|extracts",
                        "piprop": "thumbnail",
                        "pithumbsize": 960,
                        "exintro": 1,
                        "explaintext": 1,
                        "exsentences": 2,
                        "format": "json",
                    },
                )
                if resp.status_code != 200:
                    continue
                pages = sorted(
                    (resp.json().get("query", {}).get("pages", {})).values(),
                    key=lambda p: p.get("index", 99),
                )
                for page in pages:
                    ptitle = (page.get("title") or "").strip()
                    ptitle_low = ptitle.lower()
                    if any(sw in ptitle_low for sw in skip_words):
                        continue
                    pnorm = norm_key(re.sub(r"\s*\([^)]*\)\s*$", "", ptitle))
                    if pnorm != target_norm:
                        continue
                    extract_low = strip_accents(page.get("extract") or "").lower()
                    if not any(h in extract_low for h in music_hints):
                        continue
                    thumb_url = (page.get("thumbnail") or {}).get("source")
                    if not thumb_url or thumb_url.lower().endswith(".svg"):
                        continue
                    img_resp = client.get(thumb_url)
                    if img_resp.status_code == 200 and len(img_resp.content) > 2500:
                        sq = to_square_jpeg(img_resp.content, max_size=1000, portrait=True)
                        if sq:
                            return sq, thumb_url
            except Exception as exc:
                logger.debug("Wikipedia (%s) artist lookup failed for %s: %s", lang, clean_a, exc)
    return None, None


def fetch_artist_photo_info(artist: str) -> tuple[Optional[bytes], Optional[str]]:
    clean_a = clean_channel_name(artist)
    target_norm = norm_key(clean_a)
    if not target_norm or target_norm in ("desconocido", "youtube"):
        return None, None

    wiki_bytes, wiki_url = fetch_wikipedia_artist_photo(clean_a)
    if wiki_bytes:
        return wiki_bytes, wiki_url

    try:
        with httpx.Client(timeout=8.0, follow_redirects=True) as client:
            resp = client.get(
                "https://api.deezer.com/search/artist",
                params={"q": clean_a, "limit": 5},
            )
            if resp.status_code == 200:
                items = resp.json().get("data") or []
                for item in items:
                    cand_norm = norm_key(item.get("name") or "")
                    if not cand_norm:
                        continue
                    if cand_norm == target_norm or target_norm in cand_norm or cand_norm in target_norm:
                        pic_url = item.get("picture_xl") or item.get("picture_big") or item.get("picture_medium")
                        if pic_url and "default" not in pic_url:
                            img_resp = client.get(pic_url)
                            if img_resp.status_code == 200 and len(img_resp.content) > 2000:
                                sq = to_square_jpeg(img_resp.content, max_size=1000, portrait=True)
                                if sq:
                                    return sq, pic_url
    except Exception as exc:
        logger.debug("Deezer artist lookup failed for %s: %s", clean_a, exc)
    return None, None


def fetch_official_album_info(
    artist: str,
    title: str,
    video_id: Optional[str] = None,
    download_cover: bool = True,
) -> dict:
    """Resolve official studio album name, release year, and HD cover (preferring studio albums over compilations)."""
    clean_a = clean_channel_name(artist)
    clean_t = clean_song_title(title)
    artist_norm = norm_key(clean_a)
    title_norm = norm_key(clean_t)

    best_album = None
    best_year = None
    best_cover_url = None
    best_source = "none"

    with httpx.Client(timeout=10.0, follow_redirects=True) as client:
        # 1. iTunes Search API (gives studio album + exact release year + 1000x1000 cover)
        if title_norm:
            try:
                term = f"{clean_a} {clean_t}".strip()
                resp = client.get(
                    "https://itunes.apple.com/search",
                    params={"term": term, "entity": "song", "limit": 15},
                )
                if resp.status_code == 200:
                    candidates = []
                    for item in resp.json().get("results") or []:
                        ia = norm_key(item.get("artistName") or "")
                        it = norm_key(item.get("trackName") or "")
                        artist_ok = not artist_norm or artist_norm in ia or ia in artist_norm
                        title_ok = title_norm in it or it in title_norm
                        if not (artist_ok and title_ok):
                            continue
                        raw_alb = (item.get("collectionName") or "").strip()
                        if not raw_alb:
                            continue
                        alb_norm = norm_key(raw_alb)
                        is_comp = any(w in alb_norm for w in COMPILATION_KEYWORDS) or any(
                            w in it for w in ("en vivo", "live", "unplugged", "acustico")
                        )
                        is_single = alb_norm.endswith(" single") or alb_norm.endswith(" ep")
                        year_str = str(item.get("releaseDate") or "")[:4]
                        year_int = int(year_str) if year_str.isdigit() else 9999
                        art_url = item.get("artworkUrl100")
                        hd_url = re.sub(r"\d+x\d+bb", "1000x1000bb", art_url) if art_url else None
                        candidates.append(
                            (is_comp, is_single, year_int, len(raw_alb), clean_album_name(raw_alb), year_int if year_int < 9999 else None, hd_url)
                        )
                    if candidates:
                        candidates.sort(key=lambda x: (x[0], x[1], x[2], x[3]))
                        _, _, _, _, best_album, best_year, best_cover_url = candidates[0]
                        best_source = "itunes"
            except Exception as exc:
                logger.debug("iTunes album lookup failed: %s", exc)

            # 2. Deezer fallback if iTunes had no match
            if not best_album:
                try:
                    q = f"{clean_a} {clean_t}".strip()
                    resp = client.get("https://api.deezer.com/search", params={"q": q, "limit": 8})
                    if resp.status_code == 200:
                        cands = []
                        for item in resp.json().get("data") or []:
                            ia = norm_key((item.get("artist") or {}).get("name") or "")
                            it = norm_key(item.get("title") or "")
                            artist_ok = not artist_norm or artist_norm in ia or ia in artist_norm
                            title_ok = title_norm in it or it in title_norm
                            if not (artist_ok and title_ok):
                                continue
                            alb_obj = item.get("album") or {}
                            raw_alb = (alb_obj.get("title") or "").strip()
                            if not raw_alb:
                                continue
                            alb_norm = norm_key(raw_alb)
                            is_comp = any(w in alb_norm for w in COMPILATION_KEYWORDS)
                            cov = alb_obj.get("cover_xl") or alb_obj.get("cover_big")
                            cands.append((is_comp, len(raw_alb), clean_album_name(raw_alb), cov))
                        if cands:
                            cands.sort(key=lambda x: (x[0], x[1]))
                            _, _, best_album, best_cover_url = cands[0]
                            best_source = "deezer"
                except Exception as exc:
                    logger.debug("Deezer album lookup failed: %s", exc)

        cover_bytes = None
        if download_cover and best_cover_url:
            try:
                img_resp = client.get(best_cover_url)
                if img_resp.status_code == 200 and len(img_resp.content) > 2000:
                    cover_bytes = to_square_jpeg(img_resp.content, max_size=1000)
            except Exception:
                cover_bytes = None

        # 3. YouTube thumbnail fallback for cover bytes
        if download_cover and cover_bytes is None and video_id:
            for yt_url in (
                f"https://i.ytimg.com/vi/{video_id}/maxresdefault.jpg",
                f"https://i.ytimg.com/vi/{video_id}/sddefault.jpg",
                f"https://i.ytimg.com/vi/{video_id}/hqdefault.jpg",
            ):
                try:
                    resp = client.get(yt_url)
                    if resp.status_code != 200 or len(resp.content) < 2000:
                        continue
                    sq = to_square_jpeg(resp.content, max_size=1000)
                    if sq:
                        cover_bytes = sq
                        best_cover_url = yt_url
                        if best_source == "none":
                            best_source = "youtube"
                        break
                except Exception:
                    continue

    return {
        "album": best_album or clean_t or "Sencillos",
        "year": best_year,
        "cover_bytes": cover_bytes,
        "cover_source": best_source,
        "cover_url": best_cover_url,
    }


def resolve_or_create_folder(parent: Path, desired_name: str) -> Path:
    safe_name = sanitize_filename(desired_name, max_len=90)
    target_key = norm_key(safe_name)
    parent.mkdir(parents=True, exist_ok=True)
    for existing in parent.iterdir():
        if existing.is_dir() and not existing.name.startswith("."):
            if norm_key(existing.name) == target_key:
                return existing
    folder = parent / safe_name
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def reembed_album_cover(album_dir: Path, cover_jpeg: bytes, album_name: Optional[str] = None) -> int:
    """Update embedded artwork (and optional album tag) in all .m4a and .mp3 tracks under an album folder."""
    updated = 0
    for f in album_dir.rglob("*"):
        if not f.is_file():
            continue
        ext = f.suffix.lower()
        try:
            if ext == ".m4a":
                audio = MP4(str(f))
                if audio.tags is None:
                    audio.add_tags()
                audio.tags["covr"] = [MP4Cover(cover_jpeg, imageformat=MP4Cover.FORMAT_JPEG)]
                if album_name:
                    audio.tags["\xa9alb"] = [album_name]
                audio.save()
                updated += 1
            elif ext == ".mp3":
                try:
                    tags = ID3(str(f))
                except ID3NoHeaderError:
                    tags = ID3()
                tags.delall("APIC")
                tags.add(APIC(encoding=3, mime="image/jpeg", type=3, desc="Cover", data=cover_jpeg))
                if album_name:
                    tags.delall("TALB")
                    tags.add(TALB(encoding=3, text=album_name))
                tags.save(str(f), v2_version=3)
                updated += 1
        except Exception as exc:
            logger.warning("Could not re-embed cover in %s: %s", f.name, exc)
    return updated


def ensure_album_and_artist_artwork(
    artist_dir: Path,
    album_dir: Path,
    artist: str,
    album: str,
    sample_title: str,
    year: Optional[int] = None,
    video_id: Optional[str] = None,
    cover_bytes: Optional[bytes] = None,
    cover_source_hint: Optional[str] = None,
    force: bool = False,
) -> Optional[bytes]:
    cover_path = album_dir / "cover.jpg"
    album_meta_path = album_dir / "album_meta.json"
    artist_photo_path = artist_dir / "artist.jpg"
    artist_meta_path = artist_dir / "artist_meta.json"

    existing_album_meta = {}
    if album_meta_path.exists():
        try:
            existing_album_meta = json.loads(album_meta_path.read_text(encoding="utf-8"))
        except Exception:
            existing_album_meta = {}

    is_custom_cover = existing_album_meta.get("cover_source") == "custom" and cover_path.exists()
    resolved_source = existing_album_meta.get("cover_source", "unknown")
    resolved_year = year or existing_album_meta.get("year")

    if cover_bytes and (force or not is_custom_cover or cover_source_hint == "custom"):
        cover_path.write_bytes(cover_bytes)
        resolved_source = cover_source_hint or "embedded"
    elif force or not cover_path.exists():
        info = fetch_official_album_info(artist, sample_title or album, video_id=video_id, download_cover=True)
        if info["cover_bytes"]:
            cover_path.write_bytes(info["cover_bytes"])
            cover_bytes = info["cover_bytes"]
            resolved_source = info["cover_source"]
        if info["year"] and not resolved_year:
            resolved_year = info["year"]
    elif cover_path.exists():
        cover_bytes = cover_path.read_bytes()

    album_meta = {
        "artist": existing_album_meta.get("artist") or artist,
        "album": existing_album_meta.get("album") or album,
        "year": resolved_year,
        "cover_source": resolved_source,
        "updated_at": time.time(),
    }
    album_meta_path.write_text(json.dumps(album_meta, ensure_ascii=False, indent=2), encoding="utf-8")

    # Artist photo
    existing_artist_meta = {}
    if artist_meta_path.exists():
        try:
            existing_artist_meta = json.loads(artist_meta_path.read_text(encoding="utf-8"))
        except Exception:
            existing_artist_meta = {}
    is_custom_artist = existing_artist_meta.get("photo_source") == "custom" and artist_photo_path.exists()
    photo_source = existing_artist_meta.get("photo_source", "unknown")

    if (force and not is_custom_artist) or not artist_photo_path.exists():
        photo_bytes, _ = fetch_artist_photo_info(artist)
        if photo_bytes:
            artist_photo_path.write_bytes(photo_bytes)
            photo_source = "wikipedia_or_deezer"
        elif cover_bytes and not artist_photo_path.exists():
            artist_photo_path.write_bytes(cover_bytes)
            photo_source = "cover_fallback"

    artist_meta = {
        "artist": existing_artist_meta.get("artist") or artist,
        "photo_source": photo_source,
        "updated_at": time.time(),
    }
    artist_meta_path.write_text(json.dumps(artist_meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return cover_bytes


def has_direct_media(directory: Path) -> bool:
    return any(
        f.is_file()
        and f.suffix.lower() in MEDIA_EXTENSIONS
        and f.name.lower() not in ARTWORK_MEDIA_NAMES
        for f in directory.iterdir()
    )


def has_subdirectories(directory: Path) -> bool:
    return any(d.is_dir() and not d.name.startswith(".") for d in directory.iterdir())


def migrate_downloads_to_albums(base_dir: Optional[Path] = None) -> None:
    """
    Upgrade both:
    1) Legacy root-level media files -> {base_dir}/{Artist}/{Album}/{Song}/{file}
    2) Legacy 2-level Artist/Song folders -> {base_dir}/{Artist}/{Album}/{Song}/{file}
    Preserves custom uploaded covers cleanly at the Album level and syncs embedded tags across each migrated album.
    """
    root = (base_dir or DOWNLOAD_DIR).resolve()
    root.mkdir(parents=True, exist_ok=True)
    migrated_albums: dict[Path, str] = {}

    # Pass 1: Root-level loose files
    for p in list(root.iterdir()):
        if (
            not p.is_file()
            or p.name.startswith(".")
            or p.suffix.lower() not in MEDIA_EXTENSIONS
            or p.name.lower() in ARTWORK_MEDIA_NAMES
        ):
            continue
        artist, title, embedded_cover = None, None, None
        if p.suffix.lower() == ".m4a":
            try:
                mp4 = MP4(str(p))
                if mp4.tags:
                    raw_a = (mp4.tags.get("\xa9ART") or [None])[0]
                    raw_t = (mp4.tags.get("\xa9nam") or [None])[0]
                    if raw_a:
                        artist = clean_channel_name(str(raw_a))
                    if raw_t:
                        title = re.sub(
                            r"\s*\((Guitar Backing Track|Backing Track[^)]*|Solo Guitarra|Solo Voz)\)\s*$",
                            "",
                            str(raw_t),
                            flags=re.IGNORECASE,
                        ).strip()
                    if "covr" in mp4.tags and mp4.tags["covr"]:
                        embedded_cover = bytes(mp4.tags["covr"][0])
            except Exception:
                pass
        if not artist or not title:
            stem = re.sub(
                r"\s*\((Guitar Backing Track[^)]*|Backing Track[^)]*|Solo Guitarra|Solo Voz|Original)\)\s*$",
                "",
                p.stem,
                flags=re.IGNORECASE,
            ).strip()
            parts = re.split(r"\s+-\s+", stem, maxsplit=1)
            if len(parts) == 2:
                artist = artist or clean_channel_name(parts[0])
                title = title or clean_song_title(parts[1])
            else:
                artist = artist or "Sin Artista"
                title = title or clean_song_title(stem)

        alb_info = fetch_official_album_info(artist, title, download_cover=True)
        artist_dir = resolve_or_create_folder(root, artist)
        album_dir = resolve_or_create_folder(artist_dir, alb_info["album"])
        song_dir = resolve_or_create_folder(album_dir, title)
        dest = song_dir / p.name
        shutil.move(str(p), str(dest))
        ensure_album_and_artist_artwork(
            artist_dir,
            album_dir,
            artist,
            alb_info["album"],
            title,
            year=alb_info["year"],
            cover_bytes=alb_info["cover_bytes"] or embedded_cover,
            cover_source_hint=alb_info["cover_source"],
        )
        migrated_albums[album_dir] = alb_info["album"]

    # Pass 2: Legacy 2-level Artist/Song folders (where Song sits directly under Artist and contains media files)
    for artist_dir in list(root.iterdir()):
        if not artist_dir.is_dir() or artist_dir.name.startswith(".") or artist_dir.name == "_users":
            continue
        artist_name = artist_dir.name
        am_path = artist_dir / "artist_meta.json"
        if am_path.exists():
            try:
                artist_name = json.loads(am_path.read_text(encoding="utf-8")).get("artist") or artist_name
            except Exception:
                pass

        for child in list(artist_dir.iterdir()):
            if not child.is_dir() or child.name.startswith("."):
                continue
            # Never touch an album folder (already has album_meta.json or song subdirectories)
            if (child / "album_meta.json").exists() or has_subdirectories(child):
                continue
            if not has_direct_media(child):
                continue

            # Legacy 2-level Song folder!
            song_title = child.name
            video_id = None
            old_cover_bytes = None
            old_cover_is_custom = False
            sm_path = child / "song_meta.json"
            if sm_path.exists():
                try:
                    sm = json.loads(sm_path.read_text(encoding="utf-8"))
                    song_title = sm.get("title") or song_title
                    video_id = sm.get("video_id")
                    old_cover_is_custom = sm.get("cover_source") == "custom"
                except Exception:
                    pass
            if (child / "cover.jpg").exists():
                old_cover_bytes = (child / "cover.jpg").read_bytes()

            alb_info = fetch_official_album_info(
                artist_name,
                song_title,
                video_id=video_id,
                download_cover=not old_cover_is_custom,
            )
            album_name = alb_info["album"]
            album_dir = resolve_or_create_folder(artist_dir, album_name)

            # Handle edge case where album_dir == child (e.g., song title == album name)
            if album_dir.resolve() == child.resolve():
                tmp_song = artist_dir / f".migrating_{uuid.uuid4().hex[:6]}"
                child.rename(tmp_song)
                album_dir = resolve_or_create_folder(artist_dir, album_name)
                dest_song = resolve_or_create_folder(album_dir, song_title)
                for f in list(tmp_song.iterdir()):
                    if f.is_file() and f.suffix.lower() in MEDIA_EXTENSIONS and f.name.lower() not in ARTWORK_MEDIA_NAMES:
                        shutil.move(str(f), str(dest_song / f.name))
                shutil.rmtree(tmp_song, ignore_errors=True)
            else:
                dest_song = resolve_or_create_folder(album_dir, song_title)
                for f in list(child.iterdir()):
                    if f.is_file() and f.suffix.lower() in MEDIA_EXTENSIONS and f.name.lower() not in ARTWORK_MEDIA_NAMES:
                        shutil.move(str(f), str(dest_song / f.name))
                shutil.rmtree(child, ignore_errors=True)

            # Save minimal song_meta.json inside song folder
            (dest_song / "song_meta.json").write_text(
                json.dumps({"title": song_title, "video_id": video_id, "updated_at": time.time()}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

            chosen_cover = old_cover_bytes if old_cover_is_custom else (alb_info["cover_bytes"] or old_cover_bytes)
            chosen_source = "custom" if old_cover_is_custom else alb_info["cover_source"]
            ensure_album_and_artist_artwork(
                artist_dir,
                album_dir,
                artist_name,
                album_name,
                song_title,
                year=alb_info["year"],
                video_id=video_id,
                cover_bytes=chosen_cover,
                cover_source_hint=chosen_source,
                force=old_cover_is_custom,
            )
            migrated_albums[album_dir] = album_name

            logger.info("Organized into album folder: %s / %s / %s", artist_dir.name, album_dir.name, dest_song.name)

    # Pass 3: Re-embed each migrated album's final cover & album tag into all songs of that album
    for album_dir, album_name in migrated_albums.items():
        cover_file = album_dir / "cover.jpg"
        if cover_file.exists():
            try:
                reembed_album_cover(album_dir, cover_file.read_bytes(), album_name=album_name)
            except Exception as exc:
                logger.warning("Failed syncing album cover for %s: %s", album_dir, exc)


def fetch_video_info_sync(video_id: str) -> dict:
    canonical_url = f"https://www.youtube.com/watch?v={video_id}"
    ytdlp_bin = get_ytdlp_bin()
    result = None

    try:
        proc = subprocess.run(
            [
                ytdlp_bin,
                "--no-playlist",
                "--no-warnings",
                "--skip-download",
                "--dump-single-json",
                canonical_url,
            ],
            capture_output=True,
            text=True,
            timeout=25,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            info = json.loads(proc.stdout)
            raw_title = info.get("title") or f"Video {video_id}"
            raw_author = info.get("artist") or info.get("uploader") or info.get("channel") or "YouTube"
            track_name = info.get("track")

            if track_name and info.get("artist"):
                clean_artist = clean_channel_name(str(info["artist"]).split(",")[0])
                clean_title = clean_song_title(str(track_name))
            else:
                clean_artist, clean_title = parse_clean_artist_title(raw_title, raw_author)

            heights = sorted(
                {
                    int(f["height"])
                    for f in (info.get("formats") or [])
                    if f.get("height") and f.get("vcodec") not in (None, "none")
                },
                reverse=True,
            )
            res_labels = []
            for h in heights:
                label = "4K" if h >= 2160 else "2K" if h >= 1440 else f"{h}p"
                if label not in res_labels and h >= 720:
                    res_labels.append(label)

            duration_s = info.get("duration") or 0
            result = {
                "id": video_id,
                "url": canonical_url,
                "title": raw_title,
                "clean_title": clean_title,
                "clean_artist": clean_artist,
                "clean_album": clean_album_name(info.get("album") or "") or None,
                "author": clean_channel_name(raw_author),
                "thumbnail": f"https://i.ytimg.com/vi/{video_id}/hqdefault.jpg",
                "duration": format_duration(duration_s),
                "duration_seconds": int(duration_s),
                "view_count": format_views(info.get("view_count")),
                "resolutions": res_labels[:3],
                "has_cached_stems": (STEM_CACHE_DIR / video_id / "meta.json").exists(),
            }
    except Exception as exc:
        logger.warning("yt-dlp info lookup fallback to oEmbed (%s)", exc)

    if result is None:
        with httpx.Client(timeout=12.0, follow_redirects=True) as client:
            resp = client.get(
                "https://www.youtube.com/oembed",
                params={"url": canonical_url, "format": "json"},
            )
            if resp.status_code != 200:
                raise ValueError("No se encontró el video. Revisa que el enlace sea público y correcto.")
            data = resp.json()
            raw_title = data.get("title") or f"Video {video_id}"
            raw_author = data.get("author_name") or "YouTube"
            clean_artist, clean_title = parse_clean_artist_title(raw_title, raw_author)
            result = {
                "id": video_id,
                "url": canonical_url,
                "title": raw_title,
                "clean_title": clean_title,
                "clean_artist": clean_artist,
                "clean_album": None,
                "author": clean_channel_name(raw_author),
                "thumbnail": data.get("thumbnail_url") or f"https://i.ytimg.com/vi/{video_id}/hqdefault.jpg",
                "duration": "--:--",
                "duration_seconds": 0,
                "view_count": "—",
                "resolutions": [],
                "has_cached_stems": (STEM_CACHE_DIR / video_id / "meta.json").exists(),
            }

    # Resolve official studio album + year + cover preview + artist portrait
    try:
        alb_info = fetch_official_album_info(
            result["clean_artist"], result["clean_title"], video_id=video_id, download_cover=False
        )
        result["clean_album"] = alb_info["album"] or result.get("clean_album") or result["clean_title"]
        result["album_year"] = alb_info["year"]
        result["album_cover_url"] = alb_info["cover_url"]
    except Exception:
        result["clean_album"] = result.get("clean_album") or result["clean_title"]
        result["album_year"] = None
        result["album_cover_url"] = None

    try:
        _, artist_pic_url = fetch_artist_photo_info(result["clean_artist"])
        result["artist_photo_url"] = artist_pic_url
    except Exception:
        result["artist_photo_url"] = None

    return result


async def search_lrclib_lyrics(title: str, artist: str) -> Optional[dict]:
    clean_t = clean_song_title(title)
    clean_a = clean_channel_name(artist) if artist else ""
    queries = []
    if clean_a:
        queries.append({"track_name": clean_t, "artist_name": clean_a})
        queries.append({"q": f"{clean_t} {clean_a}"})
        plain_a = strip_accents(clean_a)
        plain_t = strip_accents(clean_t)
        if plain_a != clean_a or plain_t != clean_t:
            queries.append({"q": f"{plain_t} {plain_a}"})
    queries.append({"track_name": clean_t})

    artist_norm = strip_accents(clean_a).lower()
    title_norm = strip_accents(clean_t).lower()

    async with httpx.AsyncClient(timeout=12.0, follow_redirects=True) as client:
        for params in queries:
            try:
                resp = await client.get("https://lrclib.net/api/search", params=params)
                if resp.status_code != 200:
                    continue
                items = resp.json()
                if not isinstance(items, list) or not items:
                    continue

                def score(item: dict) -> tuple[int, int, int]:
                    lyrics = (item.get("plainLyrics") or "").strip()
                    if not lyrics:
                        return (0, 0, 0)
                    item_artist = strip_accents(item.get("artistName") or "").lower()
                    item_title = strip_accents(item.get("trackName") or "").lower()
                    artist_hit = 1 if (artist_norm and (artist_norm in item_artist or item_artist in artist_norm)) else 0
                    title_hit = 1 if (title_norm and (title_norm in item_title or item_title in title_norm)) else 0
                    return (1, artist_hit, title_hit)

                ranked = sorted(items, key=score, reverse=True)
                best = ranked[0]
                lyrics = (best.get("plainLyrics") or "").strip()
                if lyrics:
                    return {
                        "lyrics": lyrics,
                        "matched_artist": best.get("artistName"),
                        "matched_track": best.get("trackName"),
                    }
            except Exception as exc:
                logger.debug("LRCLIB query error: %s", exc)
    return None


def embed_m4a_tags(
    file_path: Path,
    title: str,
    artist: str,
    album: str,
    lyrics: Optional[str],
    cover_jpeg: Optional[bytes],
) -> None:
    audio = MP4(str(file_path))
    if audio.tags is None:
        audio.add_tags()
    audio.tags["\xa9nam"] = [title]
    audio.tags["\xa9ART"] = [artist]
    audio.tags["aART"] = [artist]
    audio.tags["\xa9alb"] = [album]
    if lyrics and lyrics.strip():
        audio.tags["\xa9lyr"] = [lyrics.strip()]
    if cover_jpeg:
        audio.tags["covr"] = [MP4Cover(cover_jpeg, imageformat=MP4Cover.FORMAT_JPEG)]
    audio.save()


def embed_mp3_tags(
    file_path: Path,
    title: str,
    artist: str,
    album: str,
    lyrics: Optional[str],
    cover_jpeg: Optional[bytes],
) -> None:
    try:
        tags = ID3(str(file_path))
    except ID3NoHeaderError:
        tags = ID3()
    for frame in ("TIT2", "TPE1", "TALB", "USLT", "APIC"):
        tags.delall(frame)
    tags.add(TIT2(encoding=3, text=title))
    tags.add(TPE1(encoding=3, text=artist))
    tags.add(TALB(encoding=3, text=album))
    if lyrics and lyrics.strip():
        tags.add(USLT(encoding=3, lang="spa", desc="", text=lyrics.strip()))
    if cover_jpeg:
        tags.add(APIC(encoding=3, mime="image/jpeg", type=3, desc="Cover", data=cover_jpeg))
    tags.save(str(file_path), v2_version=3)


def normalize_if_clipping(audio_ch_time: np.ndarray, ceiling: float = 0.98) -> np.ndarray:
    peak = float(np.max(np.abs(audio_ch_time)))
    if peak > ceiling:
        return audio_ch_time * (ceiling / peak)
    return audio_ch_time


def prune_stem_cache() -> None:
    dirs = [d for d in STEM_CACHE_DIR.iterdir() if d.is_dir()]
    if len(dirs) <= MAX_CACHED_SONGS:
        return
    dirs.sort(key=lambda d: d.stat().st_mtime)
    for old_dir in dirs[: len(dirs) - MAX_CACHED_SONGS]:
        shutil.rmtree(old_dir, ignore_errors=True)


def get_demucs_model():
    global _demucs_model, _demucs_device
    if _demucs_model is None:
        from demucs.pretrained import get_model

        logger.info("Loading Demucs htdemucs_6s model...")
        model = get_model("htdemucs_6s")
        model.eval()
        _demucs_device = "mps" if torch.backends.mps.is_available() else "cpu"
        model.to(_demucs_device)
        _demucs_model = model
        logger.info("Demucs htdemucs_6s loaded on device=%s", _demucs_device)
    return _demucs_model, _demucs_device


def download_audio_source(canonical_url: str, work_dir: Path, format_selector: str, merge_mp4: bool = False) -> Path:
    ytdlp_bin = get_ytdlp_bin()
    cmd = [
        ytdlp_bin,
        "--no-playlist",
        "--no-part",
        "--no-warnings",
        "-f",
        format_selector,
        "-o",
        str(work_dir / "source.%(ext)s"),
    ]
    if merge_mp4:
        cmd.extend(["--merge-output-format", "mp4"])
    cmd.append(canonical_url)

    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if proc.returncode != 0:
        lines = [ln.strip() for ln in (proc.stderr or "").splitlines() if ln.strip()]
        raise RuntimeError(lines[-1] if lines else "Error al descargar el video con yt-dlp.")

    files = [
        f
        for f in work_dir.glob("source.*")
        if f.is_file() and f.stat().st_size > 0 and not f.name.endswith(".part")
    ]
    if not files:
        raise RuntimeError("yt-dlp no generó ningún archivo descargado.")
    return files[0]


def update_job(job_id: str, **fields: Any) -> None:
    if job_id in jobs:
        jobs[job_id].update(fields)
        jobs[job_id]["updated_at"] = time.time()


def ensure_stems_cached(job_id: str, video_id: str, canonical_url: str) -> tuple[list[str], Path, int, bool]:
    cache_dir = STEM_CACHE_DIR / video_id
    meta_file = cache_dir / "meta.json"

    if meta_file.exists():
        try:
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            stems_list = meta["sources"]
            sr = int(meta["sample_rate"])
            if all((cache_dir / f"{name}.wav").exists() for name in stems_list):
                os.utime(cache_dir, None)
                update_job(
                    job_id,
                    progress=72,
                    stage="Stems encontrados en caché (¡mezcla instantánea!)...",
                    cache_hit=True,
                )
                return stems_list, cache_dir, sr, True
        except Exception:
            shutil.rmtree(cache_dir, ignore_errors=True)

    with tempfile.TemporaryDirectory(prefix=f"omni_dl_{job_id[:8]}_") as tmp:
        work = Path(tmp)
        update_job(job_id, progress=12, stage="Descargando audio en máxima calidad desde YouTube...")
        src = download_audio_source(canonical_url, work, "bestaudio/best")

        update_job(job_id, progress=24, stage="Preparando audio WAV 44.1 kHz para Demucs...")
        wav_44k = work / "input_44k.wav"
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(src),
                "-vn",
                "-ar",
                "44100",
                "-ac",
                "2",
                "-c:a",
                "pcm_f32le",
                str(wav_44k),
            ],
            check=True,
            capture_output=True,
            text=True,
        )

        audio_t_ch, sr = sf.read(str(wav_44k), dtype="float32", always_2d=True)
        audio_ch_t = audio_t_ch.T

    with _demucs_lock:
        if meta_file.exists():
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            if all((cache_dir / f"{name}.wav").exists() for name in meta["sources"]):
                return meta["sources"], cache_dir, int(meta["sample_rate"]), True

        from demucs.apply import apply_model

        update_job(job_id, progress=32, stage="Cargando Demucs 6-stem (htdemucs_6s)...")
        model, device = get_demucs_model()
        sources_names = list(model.sources)

        wav_tensor = torch.from_numpy(audio_ch_t).float()
        ref = wav_tensor.mean(0)
        mean = ref.mean()
        std = ref.std() + 1e-8
        wav_norm = (wav_tensor - mean) / std

        update_job(
            job_id,
            progress=45,
            stage="Separando 6 pistas (guitarra, voz, batería, bajo, piano, otros) con IA...",
        )

        devices_to_try = [device, "cpu"] if device == "mps" else ["cpu"]
        separated = None
        used_device = device
        for dev in devices_to_try:
            try:
                model.to(dev)
                mix = wav_norm.unsqueeze(0).to(dev)
                with torch.no_grad():
                    out = apply_model(
                        model,
                        mix,
                        shifts=1,
                        split=True,
                        overlap=0.25,
                        progress=False,
                        device=dev,
                    )[0]
                arr = (out.cpu() * std + mean).numpy()
                if not np.isfinite(arr).all():
                    raise RuntimeError(f"Demucs produjo valores inválidos en {dev}")
                separated = arr
                used_device = dev
                break
            except Exception as exc:
                logger.warning("Demucs failed on %s (%s), trying fallback", dev, exc)

        if separated is None:
            raise RuntimeError("No se pudieron separar las pistas con Demucs.")

        update_job(job_id, progress=76, stage="Guardando stems en caché local...", device=used_device)
        tmp_cache = STEM_CACHE_DIR / f".tmp_{video_id}_{job_id[:6]}"
        tmp_cache.mkdir(parents=True, exist_ok=True)
        for idx, stem_name in enumerate(sources_names):
            sf.write(str(tmp_cache / f"{stem_name}.wav"), separated[idx].T, sr, subtype="FLOAT")
        (tmp_cache / "meta.json").write_text(
            json.dumps({"sources": sources_names, "sample_rate": sr, "device": used_device}),
            encoding="utf-8",
        )
        if cache_dir.exists():
            shutil.rmtree(cache_dir, ignore_errors=True)
        tmp_cache.rename(cache_dir)
        prune_stem_cache()

        return sources_names, cache_dir, sr, False


def choose_output_path(
    artist: str,
    album: str,
    title: str,
    mode: str,
    ext: str,
    job_id: str,
    base_dir: Optional[Path] = None,
) -> tuple[Path, Path, Path, Path]:
    root = (base_dir or DOWNLOAD_DIR).resolve()
    artist_dir = resolve_or_create_folder(root, artist or "Sin Artista")
    album_dir = resolve_or_create_folder(artist_dir, album or title or "Sencillos")
    song_dir = resolve_or_create_folder(album_dir, title or "Sin título")
    _, suffix = MODE_LABELS[mode]
    base = sanitize_filename(f"{artist} - {title}{suffix}" if artist else f"{title}{suffix}")
    candidate = song_dir / f"{base}.{ext}"
    if candidate.exists():
        try:
            candidate.unlink()
        except OSError:
            candidate = song_dir / f"{base} ({job_id[:5]}).{ext}"
    return artist_dir, album_dir, song_dir, candidate


def convert_sync(job_id: str, req: ConvertRequest, video_id: str, base_dir: Optional[Path] = None) -> dict:
    root = (base_dir or DOWNLOAD_DIR).resolve()
    canonical_url = f"https://www.youtube.com/watch?v={video_id}"

    title = (req.custom_title or "").strip()
    artist = (req.custom_artist or "").strip()
    album = clean_album_name((req.custom_album or "").strip())
    album_year = None

    if not title or not artist:
        info = fetch_video_info_sync(video_id)
        title = title or info["clean_title"]
        artist = artist or info["clean_artist"]
        album = album or info.get("clean_album") or ""
        album_year = info.get("album_year")

    artist = clean_channel_name(artist)
    if not album:
        alb_info = fetch_official_album_info(artist, title, video_id=video_id, download_cover=False)
        album = alb_info["album"]
        album_year = alb_info["year"]

    lyrics = (req.custom_lyrics or "").strip() or None
    mode_title_label, _ = MODE_LABELS[req.mode]

    artist_dir, album_dir, song_dir, final_path = choose_output_path(
        artist, album, title, req.mode, req.format_type, job_id, base_dir=root
    )
    (song_dir / "song_meta.json").write_text(
        json.dumps({"title": title, "video_id": video_id, "updated_at": time.time()}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    cover = ensure_album_and_artist_artwork(
        artist_dir, album_dir, artist, album, title, year=album_year, video_id=video_id
    )

    if req.mode != "original":
        if req.format_type not in ("m4a", "wav", "mp3"):
            raise RuntimeError("Los Backing Tracks solo se exportan en .m4a, .wav o .mp3.")

        sources_names, cache_dir, sr, cache_hit = ensure_stems_cached(job_id, video_id, canonical_url)

        update_job(job_id, progress=82, stage=f"Mezclando pista ({mode_title_label})...")
        if req.mode == "guitar_backing":
            keep = [n for n in sources_names if n != "guitar"]
        elif req.mode == "instrumental_no_guitar":
            keep = [n for n in sources_names if n not in ("guitar", "vocals")]
        elif req.mode == "solo_guitar":
            keep = ["guitar"]
        elif req.mode == "solo_vocals":
            keep = ["vocals"]
        else:
            keep = sources_names

        mix_accum = None
        for name in keep:
            data_t_ch, _ = sf.read(str(cache_dir / f"{name}.wav"), dtype="float32", always_2d=True)
            if mix_accum is None:
                mix_accum = data_t_ch.T.copy()
            else:
                mix_accum += data_t_ch.T

        if mix_accum is None:
            raise RuntimeError("Error al mezclar los stems.")
        mix_accum = normalize_if_clipping(mix_accum, ceiling=0.98)

        track_display_title = f"{title} ({mode_title_label})"

        with tempfile.TemporaryDirectory(prefix=f"omni_mix_{job_id[:8]}_") as tmp:
            work = Path(tmp)
            mix_wav = work / "mix.wav"
            sf.write(str(mix_wav), mix_accum.T, sr, subtype="PCM_24")

            if req.format_type == "wav":
                update_job(job_id, progress=92, stage="Exportando WAV 24-bit sin compresión...")
                shutil.move(str(mix_wav), str(final_path))
            elif req.format_type == "m4a":
                update_job(job_id, progress=90, stage="Codificando M4A 256 kbps + carátula HD + letra...")
                out_m4a = work / "out.m4a"
                subprocess.run(
                    [
                        "ffmpeg",
                        "-y",
                        "-i",
                        str(mix_wav),
                        "-vn",
                        "-c:a",
                        "aac",
                        "-b:a",
                        "256k",
                        "-movflags",
                        "+faststart",
                        str(out_m4a),
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                embed_m4a_tags(out_m4a, track_display_title, artist, album, lyrics, cover)
                shutil.move(str(out_m4a), str(final_path))
            elif req.format_type == "mp3":
                update_job(job_id, progress=90, stage="Codificando MP3 320 kbps + carátula HD + letra...")
                out_mp3 = work / "out.mp3"
                subprocess.run(
                    [
                        "ffmpeg",
                        "-y",
                        "-i",
                        str(mix_wav),
                        "-vn",
                        "-c:a",
                        "libmp3lame",
                        "-b:a",
                        "320k",
                        "-id3v2_version",
                        "3",
                        str(out_mp3),
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                embed_mp3_tags(out_mp3, track_display_title, artist, album, lyrics, cover)
                shutil.move(str(out_mp3), str(final_path))

        rel_path = final_path.relative_to(root).as_posix()
        cover_rel = (album_dir / "cover.jpg").relative_to(root).as_posix() if (album_dir / "cover.jpg").exists() else None
        return {
            "file": final_path.name,
            "rel_path": rel_path,
            "cover_url": f"/api/media/{encode_rel_path(cover_rel)}" if cover_rel else None,
            "artist_folder": artist_dir.name,
            "album_folder": album_dir.name,
            "song_folder": song_dir.name,
            "size_bytes": final_path.stat().st_size,
            "cache_hit": cache_hit,
        }

    # Standard original downloads
    with tempfile.TemporaryDirectory(prefix=f"omni_orig_{job_id[:8]}_") as tmp:
        work = Path(tmp)
        update_job(job_id, progress=20, stage="Descargando desde YouTube...")

        if req.format_type == "m4a":
            src = download_audio_source(canonical_url, work, "bestaudio[ext=m4a]/bestaudio/best")
            update_job(job_id, progress=65, stage="Convirtiendo a Audio M4A HD (AAC 256 kbps)...")
            out_m4a = work / "out.m4a"
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    str(src),
                    "-vn",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "256k",
                    "-movflags",
                    "+faststart",
                    str(out_m4a),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            update_job(job_id, progress=88, stage="Incrustando carátula HD y letra...")
            embed_m4a_tags(out_m4a, title, artist, album, lyrics, cover)
            shutil.move(str(out_m4a), str(final_path))

        elif req.format_type == "mp3":
            src = download_audio_source(canonical_url, work, "bestaudio/best")
            update_job(job_id, progress=65, stage="Convirtiendo a MP3 Ultra (320 kbps)...")
            out_mp3 = work / "out.mp3"
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    str(src),
                    "-vn",
                    "-c:a",
                    "libmp3lame",
                    "-b:a",
                    "320k",
                    "-id3v2_version",
                    "3",
                    str(out_mp3),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            update_job(job_id, progress=88, stage="Incrustando carátula HD y letra...")
            embed_mp3_tags(out_mp3, title, artist, album, lyrics, cover)
            shutil.move(str(out_mp3), str(final_path))

        elif req.format_type == "wav":
            src = download_audio_source(canonical_url, work, "bestaudio/best")
            update_job(job_id, progress=70, stage="Exportando WAV 24-bit / 44.1 kHz...")
            out_wav = work / "out.wav"
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    str(src),
                    "-vn",
                    "-ar",
                    "44100",
                    "-ac",
                    "2",
                    "-c:a",
                    "pcm_s24le",
                    str(out_wav),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            shutil.move(str(out_wav), str(final_path))

        elif req.format_type == "mp4":
            src = download_audio_source(
                canonical_url,
                work,
                "bestvideo[ext=mp4]+bestaudio[ext=m4a]/bestvideo+bestaudio/best[ext=mp4]/best",
                merge_mp4=True,
            )
            update_job(job_id, progress=80, stage="Empaquetando video MP4 con metadatos...")
            out_mp4 = work / "out.mp4"
            proc = subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    str(src),
                    "-c",
                    "copy",
                    "-movflags",
                    "+faststart",
                    "-metadata",
                    f"title={title}",
                    "-metadata",
                    f"artist={artist}",
                    "-metadata",
                    f"album={album}",
                    str(out_mp4),
                ],
                capture_output=True,
                text=True,
            )
            if proc.returncode == 0 and out_mp4.exists():
                shutil.move(str(out_mp4), str(final_path))
            else:
                shutil.move(str(src), str(final_path))

    rel_path = final_path.relative_to(root).as_posix()
    cover_rel = (album_dir / "cover.jpg").relative_to(root).as_posix() if (album_dir / "cover.jpg").exists() else None
    return {
        "file": final_path.name,
        "rel_path": rel_path,
        "cover_url": f"/api/media/{encode_rel_path(cover_rel)}" if cover_rel else None,
        "artist_folder": artist_dir.name,
        "album_folder": album_dir.name,
        "song_folder": song_dir.name,
        "size_bytes": final_path.stat().st_size,
        "cache_hit": False,
    }


async def run_job_async(job_id: str, req: ConvertRequest, video_id: str, base_dir: Optional[Path] = None) -> None:
    async with _job_semaphore:
        try:
            result = await asyncio.to_thread(convert_sync, job_id, req, video_id, base_dir)
            update_job(
                job_id,
                status="completed",
                progress=100,
                stage="¡Archivo guardado en tu Biblioteca!",
                file=result["file"],
                rel_path=result["rel_path"],
                cover_url=result["cover_url"],
                artist_folder=result["artist_folder"],
                album_folder=result["album_folder"],
                song_folder=result["song_folder"],
                size_bytes=result["size_bytes"],
                cache_hit=result["cache_hit"],
            )
            logger.info("Job %s completed: %s", job_id, result["rel_path"])
        except Exception as exc:
            logger.exception("Job %s failed", job_id)
            update_job(
                job_id,
                status="failed",
                stage="Error en el procesamiento",
                error=str(exc),
            )


def build_library_tree(base_dir: Optional[Path] = None) -> dict:
    """Build Artist -> Albums -> Songs -> Tracks library hierarchy."""
    root = (base_dir or DOWNLOAD_DIR).resolve()
    root.mkdir(parents=True, exist_ok=True)
    artists_out = []
    total_albums = 0
    total_songs = 0
    total_tracks = 0
    total_bytes = 0

    for artist_dir in sorted(
        (d for d in root.iterdir() if d.is_dir() and not d.name.startswith(".") and d.name != "_users"),
        key=lambda d: d.stat().st_mtime,
        reverse=True,
    ):
        artist_display = artist_dir.name
        am_path = artist_dir / "artist_meta.json"
        if am_path.exists():
            try:
                artist_display = json.loads(am_path.read_text(encoding="utf-8")).get("artist") or artist_display
            except Exception:
                pass

        artist_photo = artist_dir / "artist.jpg"
        artist_photo_url = None
        if artist_photo.exists():
            rel = artist_photo.relative_to(root).as_posix()
            artist_photo_url = f"/api/media/{encode_rel_path(rel)}?v={int(artist_photo.stat().st_mtime)}"

        albums_out = []
        artist_songs_count = 0
        artist_tracks_count = 0
        artist_bytes = 0
        artist_latest_mtime = artist_dir.stat().st_mtime

        for album_dir in sorted(
            (d for d in artist_dir.iterdir() if d.is_dir() and not d.name.startswith(".")),
            key=lambda d: d.stat().st_mtime,
            reverse=True,
        ):
            album_name = album_dir.name
            album_year = None
            cover_source = None
            alb_meta_path = album_dir / "album_meta.json"
            if alb_meta_path.exists():
                try:
                    am = json.loads(alb_meta_path.read_text(encoding="utf-8"))
                    album_name = am.get("album") or album_name
                    album_year = am.get("year")
                    cover_source = am.get("cover_source")
                except Exception:
                    pass

            cover_file = album_dir / "cover.jpg"
            cover_url = None
            if cover_file.exists():
                rel = cover_file.relative_to(root).as_posix()
                cover_url = f"/api/media/{encode_rel_path(rel)}?v={int(cover_file.stat().st_mtime)}"

            animated_cover_url = None
            for anim_name in ("cover.mp4", "cover.webm"):
                anim_file = album_dir / anim_name
                if anim_file.exists():
                    rel_anim = anim_file.relative_to(root).as_posix()
                    animated_cover_url = f"/api/media/{encode_rel_path(rel_anim)}?v={int(anim_file.stat().st_mtime)}"
                    break

            songs_out = []
            album_tracks_count = 0
            album_bytes = 0
            album_latest_mtime = album_dir.stat().st_mtime
            album_modes = []

            for song_dir in sorted(
                (d for d in album_dir.iterdir() if d.is_dir() and not d.name.startswith(".")),
                key=lambda d: d.name.lower(),
            ):
                song_title = song_dir.name
                video_id = None
                sm_path = song_dir / "song_meta.json"
                if sm_path.exists():
                    try:
                        sm = json.loads(sm_path.read_text(encoding="utf-8"))
                        song_title = sm.get("title") or song_title
                        video_id = sm.get("video_id")
                    except Exception:
                        pass

                tracks_out = []
                song_bytes = 0
                song_latest_mtime = song_dir.stat().st_mtime

                for f in sorted(
                    (
                        x
                        for x in song_dir.iterdir()
                        if x.is_file()
                        and x.suffix.lower() in MEDIA_EXTENSIONS
                        and x.name.lower() not in ARTWORK_MEDIA_NAMES
                    ),
                    key=lambda x: x.stat().st_mtime,
                    reverse=True,
                ):
                    st = f.stat()
                    t_type, t_label = detect_track_type(f.name)
                    if t_type not in album_modes:
                        album_modes.append(t_type)
                    rel_path = f.relative_to(root).as_posix()
                    tracks_out.append(
                        {
                            "name": f.name,
                            "rel_path": rel_path,
                            "ext": f.suffix.lower().lstrip("."),
                            "track_type": t_type,
                            "track_label": t_label,
                            "size_bytes": st.st_size,
                            "modified_at": st.st_mtime,
                            "is_audio": f.suffix.lower() in AUDIO_EXTENSIONS,
                            "cover_url": cover_url or artist_photo_url,
                            "animated_cover_url": animated_cover_url,
                            "artist": artist_display,
                            "album": album_name,
                            "song_title": song_title,
                        }
                    )
                    song_bytes += st.st_size
                    if st.st_mtime > song_latest_mtime:
                        song_latest_mtime = st.st_mtime

                if not tracks_out:
                    continue

                songs_out.append(
                    {
                        "folder": song_dir.name,
                        "rel_dir": song_dir.relative_to(root).as_posix(),
                        "title": song_title,
                        "video_id": video_id,
                        "track_count": len(tracks_out),
                        "total_bytes": song_bytes,
                        "updated_at": song_latest_mtime,
                        "tracks": tracks_out,
                    }
                )
                album_tracks_count += len(tracks_out)
                album_bytes += song_bytes
                if song_latest_mtime > album_latest_mtime:
                    album_latest_mtime = song_latest_mtime

            if not songs_out:
                continue

            albums_out.append(
                {
                    "folder": album_dir.name,
                    "rel_dir": album_dir.relative_to(root).as_posix(),
                    "name": album_name,
                    "year": album_year,
                    "artist": artist_display,
                    "artist_folder": artist_dir.name,
                    "cover_url": cover_url,
                    "animated_cover_url": animated_cover_url,
                    "cover_source": cover_source,
                    "song_count": len(songs_out),
                    "track_count": album_tracks_count,
                    "total_bytes": album_bytes,
                    "modes": album_modes,
                    "updated_at": album_latest_mtime,
                    "songs": songs_out,
                }
            )
            artist_songs_count += len(songs_out)
            artist_tracks_count += album_tracks_count
            artist_bytes += album_bytes
            if album_latest_mtime > artist_latest_mtime:
                artist_latest_mtime = album_latest_mtime

        if not albums_out:
            continue

        # Sort albums by release year descending (unknown years last), then name
        albums_out.sort(key=lambda a: (a["year"] is None, -(a["year"] or 0), a["name"].lower()))
        cover_previews = [a["cover_url"] for a in albums_out if a["cover_url"]][:4]

        artists_out.append(
            {
                "folder": artist_dir.name,
                "name": artist_display,
                "photo_url": artist_photo_url or (cover_previews[0] if cover_previews else None),
                "cover_previews": cover_previews,
                "album_count": len(albums_out),
                "song_count": artist_songs_count,
                "track_count": artist_tracks_count,
                "total_bytes": artist_bytes,
                "updated_at": artist_latest_mtime,
                "albums": albums_out,
            }
        )
        total_albums += len(albums_out)
        total_songs += artist_songs_count
        total_tracks += artist_tracks_count
        total_bytes += artist_bytes

    artists_out.sort(key=lambda a: a["updated_at"], reverse=True)
    return {
        "stats": {
            "artists": len(artists_out),
            "albums": total_albums,
            "songs": total_songs,
            "tracks": total_tracks,
            "total_bytes": total_bytes,
        },
        "artists": artists_out,
    }


@app.on_event("startup")
async def on_startup():
    get_jwt_secret()
    await asyncio.to_thread(migrate_downloads_to_albums)


@app.get("/", response_class=HTMLResponse)
async def serve_index():
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=500, detail="Falta static/index.html")
    return HTMLResponse(content=index_path.read_text(encoding="utf-8"))


@app.get("/api/health")
async def health():
    return {
        "status": "ok",
        "service": "omnivision-studio",
        "auth_required": True,
        "ffmpeg": shutil.which("ffmpeg") is not None,
        "deno": shutil.which("deno") is not None,
        "yt_dlp": True,
        "demucs_loaded": _demucs_model is not None,
    }


@app.get("/api/auth/status")
async def auth_status(request: Request):
    users = load_users()
    user = decode_user_from_token(extract_token_from_request(request))
    return {
        "has_users": len(users) > 0,
        "authenticated": user is not None,
        "user": public_user(user) if user else None,
    }


@app.post("/api/auth/register")
async def auth_register(req: RegisterRequest, response: Response):
    username = req.username.strip()
    if not USERNAME_RE.match(username):
        raise HTTPException(
            status_code=400,
            detail="El usuario debe tener entre 3 y 40 caracteres (letras, números, ., _, @ o -).",
        )
    display_name = (req.display_name or "").strip() or username

    with _auth_lock:
        users = load_users()
        if any(u["username"].lower() == username.lower() for u in users):
            raise HTTPException(status_code=409, detail="Ese nombre de usuario ya está registrado.")
        pw_hash, salt_hex = hash_password(req.password)
        new_user = {
            "id": uuid.uuid4().hex[:12],
            "username": username,
            "display_name": display_name,
            "password_hash": pw_hash,
            "salt": salt_hex,
            "is_owner": len(users) == 0,
            "created_at": time.time(),
        }
        users.append(new_user)
        save_users(users)

    get_user_download_dir(new_user)
    token = create_access_token(new_user)
    set_auth_cookie(response, token)
    return {
        "access_token": token,
        "token_type": "bearer",
        "expires_in": JWT_EXPIRE_SECONDS,
        "user": public_user(new_user),
    }


@app.post("/api/auth/login")
async def auth_login(req: LoginRequest, response: Response):
    username = req.username.strip()
    users = load_users()
    found = next((u for u in users if u["username"].lower() == username.lower()), None)
    if not found or not verify_password(req.password, found["password_hash"], found["salt"]):
        raise HTTPException(status_code=401, detail="Usuario o contraseña incorrectos.")

    token = create_access_token(found)
    set_auth_cookie(response, token)
    return {
        "access_token": token,
        "token_type": "bearer",
        "expires_in": JWT_EXPIRE_SECONDS,
        "user": public_user(found),
    }


@app.post("/api/auth/logout")
async def auth_logout(response: Response):
    response.delete_cookie(key=JWT_COOKIE_NAME, path="/")
    return {"status": "ok"}


@app.get("/api/auth/me")
async def auth_me(current_user: dict = Depends(get_current_user)):
    return {"user": public_user(current_user)}


@app.post("/api/info")
async def get_info(req: InfoRequest, current_user: dict = Depends(get_current_user)):
    video_id = extract_youtube_video_id(req.url)
    if not video_id:
        raise HTTPException(status_code=400, detail="La URL no parece un enlace válido de YouTube.")
    try:
        return await asyncio.to_thread(fetch_video_info_sync, video_id)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/lyrics")
async def get_lyrics(req: LyricsRequest, current_user: dict = Depends(get_current_user)):
    result = await search_lrclib_lyrics(req.title, req.artist or "")
    if result:
        return {
            "status": "success",
            "lyrics": result["lyrics"],
            "source": "LRCLIB",
            "matched_artist": result["matched_artist"],
            "matched_track": result["matched_track"],
        }
    return {
        "status": "not_found",
        "message": "No se encontró la letra automáticamente. Puedes pegarla aquí manualmente.",
    }


@app.post("/api/convert")
async def start_convert(req: ConvertRequest, current_user: dict = Depends(get_current_user)):
    video_id = extract_youtube_video_id(req.url)
    if not video_id:
        raise HTTPException(status_code=400, detail="La URL no parece un enlace válido de YouTube.")

    user_dir = get_user_download_dir(current_user)
    job_id = uuid.uuid4().hex
    jobs[job_id] = {
        "owner_id": current_user["id"],
        "status": "processing",
        "progress": 5,
        "stage": "Iniciando tarea...",
        "mode": req.mode,
        "format_type": req.format_type,
        "cache_hit": False,
        "updated_at": time.time(),
    }
    asyncio.create_task(run_job_async(job_id, req, video_id, user_dir))
    return {"job_id": job_id, "status": "processing"}


@app.get("/api/status/{job_id}")
async def get_status(job_id: str, current_user: dict = Depends(get_current_user)):
    job = jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Tarea no encontrada.")
    if job.get("owner_id") and job["owner_id"] != current_user["id"]:
        raise HTTPException(status_code=403, detail="No tienes permiso para ver esta tarea.")
    return {
        "status": job["status"],
        "progress": job.get("progress", 0),
        "stage": job.get("stage", ""),
        "file": job.get("file"),
        "rel_path": job.get("rel_path"),
        "cover_url": job.get("cover_url"),
        "artist_folder": job.get("artist_folder"),
        "album_folder": job.get("album_folder"),
        "song_folder": job.get("song_folder"),
        "size_bytes": job.get("size_bytes"),
        "cache_hit": job.get("cache_hit", False),
        "error": job.get("error"),
    }


@app.get("/api/library")
async def get_library(current_user: dict = Depends(get_current_user)):
    user_dir = get_user_download_dir(current_user)
    return await asyncio.to_thread(build_library_tree, user_dir)


@app.post("/api/library/refresh-art")
async def refresh_artwork(req: RefreshArtRequest, current_user: dict = Depends(get_current_user)):
    user_dir = get_user_download_dir(current_user)
    artist_dir = safe_resolve_under(user_dir, req.artist_folder)
    if not artist_dir.is_dir():
        raise HTTPException(status_code=404, detail="Carpeta de artista no encontrada.")

    target_album_name = req.album_folder or req.song_folder

    def _refresh():
        artist_name = artist_dir.name
        am_path = artist_dir / "artist_meta.json"
        if am_path.exists():
            try:
                artist_name = json.loads(am_path.read_text(encoding="utf-8")).get("artist") or artist_name
            except Exception:
                pass

        if target_album_name:
            album_dir = safe_resolve_under(artist_dir, target_album_name)
            if not album_dir.is_dir():
                raise HTTPException(status_code=404, detail="Carpeta de álbum no encontrada.")
            sample_title = album_dir.name
            sample_vid = None
            for sdir in album_dir.iterdir():
                if sdir.is_dir() and not sdir.name.startswith("."):
                    sample_title = sdir.name
                    sm = sdir / "song_meta.json"
                    if sm.exists():
                        try:
                            d = json.loads(sm.read_text(encoding="utf-8"))
                            sample_title = d.get("title") or sample_title
                            sample_vid = d.get("video_id")
                        except Exception:
                            pass
                    break
            cover = ensure_album_and_artist_artwork(
                artist_dir, album_dir, artist_name, album_dir.name, sample_title, video_id=sample_vid, force=True
            )
            if cover:
                reembed_album_cover(album_dir, cover)
        else:
            photo_bytes, _ = fetch_artist_photo_info(artist_name)
            if photo_bytes:
                (artist_dir / "artist.jpg").write_bytes(photo_bytes)
                am_path.write_text(
                    json.dumps({"artist": artist_name, "photo_source": "wikipedia_or_deezer", "updated_at": time.time()}, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )

    await asyncio.to_thread(_refresh)
    return {"status": "ok"}


@app.post("/api/library/upload-art")
async def upload_custom_artwork(req: UploadArtRequest, current_user: dict = Depends(get_current_user)):
    user_dir = get_user_download_dir(current_user)
    artist_dir = safe_resolve_under(user_dir, req.artist_folder)
    if not artist_dir.is_dir():
        raise HTTPException(status_code=404, detail="Carpeta de artista no encontrada.")

    target_album_name = req.album_folder or req.song_folder
    header_part = req.image_data_url.split(",", 1)[0].lower() if "," in req.image_data_url else ""
    raw_b64 = req.image_data_url.split(",", 1)[-1].strip()
    try:
        raw_bytes = base64.b64decode(raw_b64)
    except Exception:
        raise HTTPException(status_code=400, detail="Archivo de carátula inválido.")

    is_video = "video/mp4" in header_part or "video/webm" in header_part
    if is_video:
        if not target_album_name:
            raise HTTPException(status_code=400, detail="Las carátulas animadas en video solo aplican a álbumes.")
        if len(raw_bytes) > 25 * 1024 * 1024:
            raise HTTPException(status_code=400, detail="El video animado debe pesar menos de 25 MB.")

        def _save_video():
            album_dir = safe_resolve_under(artist_dir, target_album_name)
            if not album_dir.is_dir():
                raise HTTPException(status_code=404, detail="Carpeta de álbum no encontrada.")
            ext = ".webm" if "video/webm" in header_part else ".mp4"
            tmp_in = album_dir / f".upload_cover{ext}"
            out_mp4 = album_dir / "cover.mp4"
            tmp_in.write_bytes(raw_bytes)
            try:
                proc = subprocess.run(
                    [
                        get_ffmpeg_bin(),
                        "-y",
                        "-v", "error",
                        "-i", str(tmp_in),
                        "-an",
                        "-c:v", "libx264",
                        "-pix_fmt", "yuv420p",
                        "-movflags", "+faststart",
                        str(out_mp4),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                if proc.returncode != 0:
                    raise RuntimeError(proc.stderr or "No se pudo convertir el video de carátula.")
                if not (album_dir / "cover.jpg").exists():
                    subprocess.run(
                        [get_ffmpeg_bin(), "-y", "-v", "error", "-i", str(out_mp4), "-vframes", "1", str(album_dir / "cover.jpg")],
                        capture_output=True,
                        timeout=15,
                    )
            finally:
                tmp_in.unlink(missing_ok=True)
            return {"status": "ok", "target": "album_animated"}

        return await asyncio.to_thread(_save_video)

    is_portrait = target_album_name is None
    if is_portrait:
        # Preserve wide landscape framing for artist photos/banners (so group shots aren't cropped)
        try:
            with Image.open(io.BytesIO(raw_bytes)) as im:
                im = im.convert("RGB")
                if min(im.size) < 180:
                    square_jpeg = None
                else:
                    im.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
                    out = io.BytesIO()
                    im.save(out, format="JPEG", quality=92, optimize=True)
                    square_jpeg = out.getvalue()
        except Exception:
            square_jpeg = None
    else:
        square_jpeg = to_square_jpeg(raw_bytes, max_size=1200, portrait=False)
    if not square_jpeg:
        raise HTTPException(status_code=400, detail="No se pudo procesar la imagen (usa JPG, PNG, WebP o MP4).")

    def _save():
        if target_album_name:
            album_dir = safe_resolve_under(artist_dir, target_album_name)
            if not album_dir.is_dir():
                raise HTTPException(status_code=404, detail="Carpeta de álbum no encontrada.")
            (album_dir / "cover.jpg").write_bytes(square_jpeg)
            am_path = album_dir / "album_meta.json"
            meta = {}
            if am_path.exists():
                try:
                    meta = json.loads(am_path.read_text(encoding="utf-8"))
                except Exception:
                    meta = {}
            meta["album"] = meta.get("album") or album_dir.name
            meta["artist"] = meta.get("artist") or artist_dir.name
            meta["cover_source"] = "custom"
            meta["updated_at"] = time.time()
            am_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
            count = reembed_album_cover(album_dir, square_jpeg)
            return {"status": "ok", "target": "album", "embedded_tracks": count}

        (artist_dir / "artist.jpg").write_bytes(square_jpeg)
        am_path = artist_dir / "artist_meta.json"
        meta = {}
        if am_path.exists():
            try:
                meta = json.loads(am_path.read_text(encoding="utf-8"))
            except Exception:
                meta = {}
        meta["artist"] = meta.get("artist") or artist_dir.name
        meta["photo_source"] = "custom"
        meta["updated_at"] = time.time()
        am_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        return {"status": "ok", "target": "artist"}

    return await asyncio.to_thread(_save)


@app.get("/api/media/{filepath:path}")
async def serve_media(filepath: str, current_user: dict = Depends(get_current_user)):
    user_dir = get_user_download_dir(current_user)
    target = safe_resolve_under(user_dir, filepath)
    ext = target.suffix.lower()
    if not target.is_file() or ext not in (".jpg", ".jpeg", ".png", ".webp", ".mp4", ".webm"):
        raise HTTPException(status_code=404, detail="Archivo multimedia no encontrado.")
    media_map = {
        ".png": "image/png",
        ".webp": "image/webp",
        ".mp4": "video/mp4",
        ".webm": "video/webm",
    }
    media_type = media_map.get(ext, "image/jpeg")
    return FileResponse(path=str(target), media_type=media_type)


@app.get("/api/download/{filepath:path}")
async def download_file(
    filepath: str,
    inline: bool = Query(default=False),
    current_user: dict = Depends(get_current_user),
):
    user_dir = get_user_download_dir(current_user)
    target = safe_resolve_under(user_dir, filepath)
    if not target.is_file():
        raise HTTPException(status_code=404, detail="Archivo no encontrado.")
    media_types = {
        ".m4a": "audio/mp4",
        ".wav": "audio/wav",
        ".mp3": "audio/mpeg",
        ".mp4": "video/mp4",
    }
    media_type = media_types.get(target.suffix.lower(), "application/octet-stream")
    if inline:
        return FileResponse(path=str(target), media_type=media_type)
    return FileResponse(path=str(target), filename=target.name, media_type=media_type)


@app.get("/api/files")
async def list_files(current_user: dict = Depends(get_current_user)):
    user_dir = get_user_download_dir(current_user)
    lib = await asyncio.to_thread(build_library_tree, user_dir)
    flat = []
    for artist in lib["artists"]:
        for album in artist["albums"]:
            for song in album["songs"]:
                for track in song["tracks"]:
                    flat.append(track)
    flat.sort(key=lambda x: x["modified_at"], reverse=True)
    return {"files": flat[:50]}


@app.post("/api/reveal/{filepath:path}")
async def reveal_in_folder(filepath: str, current_user: dict = Depends(get_current_user)):
    user_dir = get_user_download_dir(current_user)
    target = safe_resolve_under(user_dir, filepath)
    if not target.exists():
        raise HTTPException(status_code=404, detail="Ruta no encontrada.")
    if target.is_dir():
        subprocess.Popen(["open", str(target)])
    else:
        subprocess.Popen(["open", "-R", str(target)])
    return {"status": "ok"}


@app.post("/api/open-folder")
async def open_downloads_folder(current_user: dict = Depends(get_current_user)):
    user_dir = get_user_download_dir(current_user)
    subprocess.Popen(["open", str(user_dir)])
    return {"status": "ok"}


@app.delete("/api/files/{filepath:path}")
async def delete_file(filepath: str, current_user: dict = Depends(get_current_user)):
    user_dir = get_user_download_dir(current_user)
    target = safe_resolve_under(user_dir, filepath)
    if not target.is_file():
        raise HTTPException(status_code=404, detail="Archivo no encontrado.")
    song_dir = target.parent
    album_dir = song_dir.parent
    artist_dir = album_dir.parent
    target.unlink()

    if song_dir != user_dir and song_dir.is_dir():
        if not has_direct_media(song_dir):
            shutil.rmtree(song_dir, ignore_errors=True)
            if album_dir != user_dir and album_dir.is_dir():
                has_songs = any(d.is_dir() and not d.name.startswith(".") for d in album_dir.iterdir())
                if not has_songs:
                    shutil.rmtree(album_dir, ignore_errors=True)
                    if artist_dir != user_dir and artist_dir.is_dir():
                        has_albums = any(d.is_dir() and not d.name.startswith(".") for d in artist_dir.iterdir())
                        if not has_albums:
                            shutil.rmtree(artist_dir, ignore_errors=True)

    return {"status": "deleted", "file": filepath}


def _favorites_file() -> Path:
    AUTH_DATA_DIR.mkdir(parents=True, exist_ok=True)
    return AUTH_DATA_DIR / "favorites.json"


def load_all_favorites() -> dict[str, list[str]]:
    fp = _favorites_file()
    if not fp.exists():
        return {}
    try:
        data = json.loads(fp.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_all_favorites(data: dict[str, list[str]]) -> None:
    fp = _favorites_file()
    tmp = fp.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(fp)


def extract_embedded_lyrics(target: Path) -> Optional[str]:
    ext = target.suffix.lower()
    try:
        if ext == ".m4a":
            mp4 = MP4(str(target))
            if mp4.tags and "\xa9lyr" in mp4.tags and mp4.tags["\xa9lyr"]:
                text = str(mp4.tags["\xa9lyr"][0]).strip()
                if text:
                    return text
        elif ext == ".mp3":
            tags = ID3(str(target))
            for frame in tags.getall("USLT"):
                text = str(frame.text).strip()
                if text:
                    return text
    except Exception:
        return None
    return None


@app.get("/api/favorites")
async def get_favorites(current_user: dict = Depends(get_current_user)):
    with _auth_lock:
        all_favs = load_all_favorites()
    return {"favorites": all_favs.get(current_user["id"], [])}


@app.post("/api/favorites/toggle")
async def toggle_favorite(req: FavoriteToggleRequest, current_user: dict = Depends(get_current_user)):
    user_dir = get_user_download_dir(current_user)
    target = safe_resolve_under(user_dir, req.rel_path)
    if not target.is_file():
        raise HTTPException(status_code=404, detail="Pista no encontrada.")
    rel_norm = target.relative_to(user_dir).as_posix()
    with _auth_lock:
        all_favs = load_all_favorites()
        user_favs = list(all_favs.get(current_user["id"], []))
        if rel_norm in user_favs:
            user_favs.remove(rel_norm)
            liked = False
        else:
            user_favs.insert(0, rel_norm)
            liked = True
        all_favs[current_user["id"]] = user_favs
        save_all_favorites(all_favs)
    return {"liked": liked, "favorites": user_favs}


@app.get("/api/track-lyrics/{filepath:path}")
async def get_track_lyrics(filepath: str, current_user: dict = Depends(get_current_user)):
    user_dir = get_user_download_dir(current_user)
    target = safe_resolve_under(user_dir, filepath)
    if not target.is_file():
        raise HTTPException(status_code=404, detail="Pista no encontrada.")

    embedded = await asyncio.to_thread(extract_embedded_lyrics, target)
    if embedded:
        return {"status": "success", "lyrics": embedded, "source": "embedded"}

    # Fallback to LRCLIB using folder hierarchy (Artist / Album / Song)
    song_dir = target.parent
    album_dir = song_dir.parent
    artist_dir = album_dir.parent
    song_title = song_dir.name if song_dir != user_dir else target.stem
    artist_name = artist_dir.name if artist_dir != user_dir else ""
    result = await search_lrclib_lyrics(song_title, artist_name)
    if result and result.get("lyrics"):
        return {"status": "success", "lyrics": result["lyrics"], "source": "LRCLIB"}
    return {"status": "not_found", "lyrics": ""}

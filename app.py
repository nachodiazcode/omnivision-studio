import asyncio
import io
import json
import logging
import os
import re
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
import numpy as np
import soundfile as sf
import torch
from fastapi import FastAPI, HTTPException, Query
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
STEM_CACHE_DIR = Path(os.getenv("OMNIVISION_STEM_CACHE_DIR", "/tmp/omnivision_stems_cache")).resolve()
MAX_CACHED_SONGS = int(os.getenv("OMNIVISION_MAX_CACHED_SONGS", "8"))

DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)
STEM_CACHE_DIR.mkdir(parents=True, exist_ok=True)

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

app = FastAPI(title="OmniVision Studio", version="2.2.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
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


class RefreshArtRequest(BaseModel):
    artist_folder: str = Field(..., min_length=1, max_length=200)
    song_folder: Optional[str] = Field(default=None, max_length=200)


class UploadArtRequest(BaseModel):
    artist_folder: str = Field(..., min_length=1, max_length=200)
    song_folder: Optional[str] = Field(default=None, max_length=200)
    image_data_url: str = Field(..., min_length=20, max_length=15_000_000)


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
        # For artist portraits, keep upper framing so heads aren't cropped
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

    headers = {"User-Agent": "OmniVisionStudio/2.2 (local music studio)"}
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

    # 1. Prefer real portrait from Wikipedia (avoids random album covers Deezer sometimes returns)
    wiki_bytes, wiki_url = fetch_wikipedia_artist_photo(clean_a)
    if wiki_bytes:
        return wiki_bytes, wiki_url

    # 2. Fallback to Deezer artist photo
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


def fetch_official_cover_info(artist: str, title: str, video_id: Optional[str] = None) -> tuple[Optional[bytes], str, Optional[str]]:
    artist_norm = norm_key(clean_channel_name(artist))
    title_norm = norm_key(clean_song_title(title))

    with httpx.Client(timeout=10.0, follow_redirects=True) as client:
        # 1. Official Apple Music / iTunes 1000x1000 album cover
        if title_norm:
            try:
                term = f"{clean_channel_name(artist)} {clean_song_title(title)}".strip()
                resp = client.get(
                    "https://itunes.apple.com/search",
                    params={"term": term, "entity": "song", "limit": 5},
                )
                if resp.status_code == 200:
                    for item in resp.json().get("results") or []:
                        ia = norm_key(item.get("artistName") or "")
                        it = norm_key(item.get("trackName") or "")
                        artist_ok = not artist_norm or artist_norm in ia or ia in artist_norm
                        title_ok = title_norm in it or it in title_norm
                        if artist_ok and title_ok and item.get("artworkUrl100"):
                            hd_url = re.sub(r"\d+x\d+bb", "1000x1000bb", item["artworkUrl100"])
                            img_resp = client.get(hd_url)
                            if img_resp.status_code == 200 and len(img_resp.content) > 2000:
                                sq = to_square_jpeg(img_resp.content, max_size=1000)
                                if sq:
                                    return sq, "itunes", hd_url
            except Exception as exc:
                logger.debug("iTunes cover lookup failed: %s", exc)

            # 2. Deezer album cover fallback
            try:
                q = f"{clean_channel_name(artist)} {clean_song_title(title)}".strip()
                resp = client.get("https://api.deezer.com/search", params={"q": q, "limit": 5})
                if resp.status_code == 200:
                    for item in resp.json().get("data") or []:
                        ia = norm_key((item.get("artist") or {}).get("name") or "")
                        it = norm_key(item.get("title") or "")
                        artist_ok = not artist_norm or artist_norm in ia or ia in artist_norm
                        title_ok = title_norm in it or it in title_norm
                        album = item.get("album") or {}
                        cover_url = album.get("cover_xl") or album.get("cover_big")
                        if artist_ok and title_ok and cover_url:
                            img_resp = client.get(cover_url)
                            if img_resp.status_code == 200 and len(img_resp.content) > 2000:
                                sq = to_square_jpeg(img_resp.content, max_size=1000)
                                if sq:
                                    return sq, "deezer", cover_url
            except Exception as exc:
                logger.debug("Deezer cover lookup failed: %s", exc)

        # 3. YouTube HD thumbnail center-cropped to 1:1 square
        if video_id:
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
                        return sq, "youtube", yt_url
                except Exception:
                    continue

    return None, "none", None


def fetch_square_cover_jpeg(video_id: str, artist: str = "", title: str = "") -> Optional[bytes]:
    img_bytes, _, _ = fetch_official_cover_info(artist, title, video_id)
    return img_bytes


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


def ensure_folder_artwork(
    artist_dir: Path,
    song_dir: Path,
    artist: str,
    title: str,
    video_id: Optional[str] = None,
    cover_bytes: Optional[bytes] = None,
    force: bool = False,
) -> Optional[bytes]:
    cover_path = song_dir / "cover.jpg"
    song_meta_path = song_dir / "song_meta.json"
    artist_photo_path = artist_dir / "artist.jpg"
    artist_meta_path = artist_dir / "artist_meta.json"

    cover_source = "cached"
    if cover_bytes:
        cover_path.write_bytes(cover_bytes)
        cover_source = "embedded"
    elif force or not cover_path.exists():
        fetched, src, _ = fetch_official_cover_info(artist, title, video_id)
        if fetched:
            cover_path.write_bytes(fetched)
            cover_bytes = fetched
            cover_source = src
    elif cover_path.exists():
        cover_bytes = cover_path.read_bytes()

    existing_meta = {}
    if song_meta_path.exists():
        try:
            existing_meta = json.loads(song_meta_path.read_text(encoding="utf-8"))
        except Exception:
            existing_meta = {}
    song_meta = {
        "artist": artist,
        "title": title,
        "video_id": video_id or existing_meta.get("video_id"),
        "cover_source": cover_source if cover_source != "cached" else existing_meta.get("cover_source", "unknown"),
        "updated_at": time.time(),
    }
    song_meta_path.write_text(json.dumps(song_meta, ensure_ascii=False, indent=2), encoding="utf-8")

    photo_source = "cached"
    if force or not artist_photo_path.exists():
        photo_bytes, _ = fetch_artist_photo_info(artist)
        if photo_bytes:
            artist_photo_path.write_bytes(photo_bytes)
            photo_source = "deezer"
        elif cover_bytes and not artist_photo_path.exists():
            artist_photo_path.write_bytes(cover_bytes)
            photo_source = "cover_fallback"

    existing_artist_meta = {}
    if artist_meta_path.exists():
        try:
            existing_artist_meta = json.loads(artist_meta_path.read_text(encoding="utf-8"))
        except Exception:
            existing_artist_meta = {}
    artist_meta = {
        "artist": existing_artist_meta.get("artist") or artist,
        "photo_source": photo_source if photo_source != "cached" else existing_artist_meta.get("photo_source", "unknown"),
        "updated_at": time.time(),
    }
    artist_meta_path.write_text(json.dumps(artist_meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return cover_bytes


def migrate_flat_downloads() -> None:
    """Move any legacy root-level media files inside DOWNLOAD_DIR into Artist/Song folders."""
    for p in list(DOWNLOAD_DIR.iterdir()):
        if not p.is_file() or p.name.startswith("."):
            continue
        if p.suffix.lower() not in MEDIA_EXTENSIONS:
            continue

        artist = None
        title = None
        embedded_cover = None

        # Try reading clean tags from M4A files first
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
                            r"\s*\((Guitar Backing Track|Backing Track[^)]*|Solo Guitarra)\)\s*$",
                            "",
                            str(raw_t),
                            flags=re.IGNORECASE,
                        ).strip()
                    if "covr" in mp4.tags and mp4.tags["covr"]:
                        embedded_cover = bytes(mp4.tags["covr"][0])
            except Exception:
                pass

        # Fallback to parsing filename
        if not artist or not title:
            stem = re.sub(
                r"\s*\((Guitar Backing Track[^)]*|Backing Track[^)]*|Solo Guitarra|Original)\)\s*$",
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

        artist_dir = resolve_or_create_folder(DOWNLOAD_DIR, artist)
        song_dir = resolve_or_create_folder(artist_dir, title)
        dest = song_dir / p.name
        if dest.exists():
            dest = song_dir / f"{p.stem} ({int(time.time()) % 1000}){p.suffix}"
        shutil.move(str(p), str(dest))
        logger.info("Migrated legacy track to Drive folder: %s -> %s", p.name, dest.relative_to(DOWNLOAD_DIR))
        try:
            ensure_folder_artwork(artist_dir, song_dir, artist, title, cover_bytes=embedded_cover)
        except Exception as exc:
            logger.debug("Artwork fetch during migration skipped: %s", exc)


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
                "author": clean_channel_name(raw_author),
                "thumbnail": data.get("thumbnail_url") or f"https://i.ytimg.com/vi/{video_id}/hqdefault.jpg",
                "duration": "--:--",
                "duration_seconds": 0,
                "view_count": "—",
                "resolutions": [],
                "has_cached_stems": (STEM_CACHE_DIR / video_id / "meta.json").exists(),
            }

    # Quick best-effort official artist photo URL for the Studio preview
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

        device_label = "GPU Local (MPS)" if device == "mps" else "CPU"
        update_job(
            job_id,
            progress=45,
            stage=f"Separando 6 pistas (guitarra, voz, batería, bajo, piano, otros) en {device_label}...",
            device=device,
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


def choose_output_path(artist: str, title: str, mode: str, ext: str, job_id: str) -> tuple[Path, Path, Path]:
    artist_dir = resolve_or_create_folder(DOWNLOAD_DIR, artist or "Sin Artista")
    song_dir = resolve_or_create_folder(artist_dir, title or "Sin título")
    _, suffix = MODE_LABELS[mode]
    base = sanitize_filename(f"{artist} - {title}{suffix}" if artist else f"{title}{suffix}")
    candidate = song_dir / f"{base}.{ext}"
    if candidate.exists():
        try:
            candidate.unlink()
        except OSError:
            candidate = song_dir / f"{base} ({job_id[:5]}).{ext}"
    return artist_dir, song_dir, candidate


def convert_sync(job_id: str, req: ConvertRequest, video_id: str) -> dict:
    canonical_url = f"https://www.youtube.com/watch?v={video_id}"

    title = (req.custom_title or "").strip()
    artist = (req.custom_artist or "").strip()
    if not title or not artist:
        info = fetch_video_info_sync(video_id)
        title = title or info["clean_title"]
        artist = artist or info["clean_artist"]

    artist = clean_channel_name(artist)
    lyrics = (req.custom_lyrics or "").strip() or None
    mode_title_label, _ = MODE_LABELS[req.mode]

    artist_dir, song_dir, final_path = choose_output_path(artist, title, req.mode, req.format_type, job_id)
    cover = ensure_folder_artwork(artist_dir, song_dir, artist, title, video_id=video_id)

    # Backing track modes (Demucs 6-stem)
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
        album_name = f"{title} - Backing Track"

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
                embed_m4a_tags(out_m4a, track_display_title, artist, album_name, lyrics, cover)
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
                embed_mp3_tags(out_mp3, track_display_title, artist, album_name, lyrics, cover)
                shutil.move(str(out_mp3), str(final_path))

        rel_path = final_path.relative_to(DOWNLOAD_DIR).as_posix()
        cover_rel = (song_dir / "cover.jpg").relative_to(DOWNLOAD_DIR).as_posix() if (song_dir / "cover.jpg").exists() else None
        return {
            "file": final_path.name,
            "rel_path": rel_path,
            "cover_url": f"/api/media/{encode_rel_path(cover_rel)}" if cover_rel else None,
            "artist_folder": artist_dir.name,
            "song_folder": song_dir.name,
            "size_bytes": final_path.stat().st_size,
            "cache_hit": cache_hit,
        }

    # Standard original downloads (m4a / mp3 / wav / mp4)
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
            embed_m4a_tags(out_m4a, title, artist, f"{title} - Single", lyrics, cover)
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
            embed_mp3_tags(out_mp3, title, artist, f"{title} - Single", lyrics, cover)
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
                    str(out_mp4),
                ],
                capture_output=True,
                text=True,
            )
            if proc.returncode == 0 and out_mp4.exists():
                shutil.move(str(out_mp4), str(final_path))
            else:
                shutil.move(str(src), str(final_path))

    rel_path = final_path.relative_to(DOWNLOAD_DIR).as_posix()
    cover_rel = (song_dir / "cover.jpg").relative_to(DOWNLOAD_DIR).as_posix() if (song_dir / "cover.jpg").exists() else None
    return {
        "file": final_path.name,
        "rel_path": rel_path,
        "cover_url": f"/api/media/{encode_rel_path(cover_rel)}" if cover_rel else None,
        "artist_folder": artist_dir.name,
        "song_folder": song_dir.name,
        "size_bytes": final_path.stat().st_size,
        "cache_hit": False,
    }


async def run_job_async(job_id: str, req: ConvertRequest, video_id: str) -> None:
    async with _job_semaphore:
        try:
            result = await asyncio.to_thread(convert_sync, job_id, req, video_id)
            update_job(
                job_id,
                status="completed",
                progress=100,
                stage="¡Archivo guardado en tu Biblioteca!",
                file=result["file"],
                rel_path=result["rel_path"],
                cover_url=result["cover_url"],
                artist_folder=result["artist_folder"],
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


def build_drive_library() -> dict:
    artists_out = []
    total_songs = 0
    total_tracks = 0
    total_bytes = 0

    for artist_dir in sorted(
        (d for d in DOWNLOAD_DIR.iterdir() if d.is_dir() and not d.name.startswith(".")),
        key=lambda d: d.stat().st_mtime,
        reverse=True,
    ):
        artist_meta_path = artist_dir / "artist_meta.json"
        artist_display = artist_dir.name
        if artist_meta_path.exists():
            try:
                am = json.loads(artist_meta_path.read_text(encoding="utf-8"))
                artist_display = am.get("artist") or artist_display
            except Exception:
                pass

        artist_photo = artist_dir / "artist.jpg"
        artist_photo_url = None
        if artist_photo.exists():
            rel = artist_photo.relative_to(DOWNLOAD_DIR).as_posix()
            artist_photo_url = f"/api/media/{encode_rel_path(rel)}?v={int(artist_photo.stat().st_mtime)}"

        songs_out = []
        artist_tracks_count = 0
        artist_bytes = 0
        artist_latest_mtime = artist_dir.stat().st_mtime

        for song_dir in sorted(
            (d for d in artist_dir.iterdir() if d.is_dir() and not d.name.startswith(".")),
            key=lambda d: d.stat().st_mtime,
            reverse=True,
        ):
            song_meta_path = song_dir / "song_meta.json"
            song_title = song_dir.name
            video_id = None
            cover_source = None
            if song_meta_path.exists():
                try:
                    sm = json.loads(song_meta_path.read_text(encoding="utf-8"))
                    song_title = sm.get("title") or song_title
                    video_id = sm.get("video_id")
                    cover_source = sm.get("cover_source")
                except Exception:
                    pass

            cover_file = song_dir / "cover.jpg"
            cover_url = None
            if cover_file.exists():
                rel = cover_file.relative_to(DOWNLOAD_DIR).as_posix()
                cover_url = f"/api/media/{encode_rel_path(rel)}?v={int(cover_file.stat().st_mtime)}"

            tracks_out = []
            song_bytes = 0
            song_latest_mtime = song_dir.stat().st_mtime
            modes_seen = []

            for f in sorted(
                (x for x in song_dir.iterdir() if x.is_file() and x.suffix.lower() in MEDIA_EXTENSIONS),
                key=lambda x: x.stat().st_mtime,
                reverse=True,
            ):
                st = f.stat()
                t_type, t_label = detect_track_type(f.name)
                if t_type not in modes_seen:
                    modes_seen.append(t_type)
                rel_path = f.relative_to(DOWNLOAD_DIR).as_posix()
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
                        "artist": artist_display,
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
                    "rel_dir": song_dir.relative_to(DOWNLOAD_DIR).as_posix(),
                    "title": song_title,
                    "artist": artist_display,
                    "artist_folder": artist_dir.name,
                    "cover_url": cover_url,
                    "cover_source": cover_source,
                    "video_id": video_id,
                    "track_count": len(tracks_out),
                    "total_bytes": song_bytes,
                    "modes": modes_seen,
                    "updated_at": song_latest_mtime,
                    "tracks": tracks_out,
                }
            )
            artist_tracks_count += len(tracks_out)
            artist_bytes += song_bytes
            if song_latest_mtime > artist_latest_mtime:
                artist_latest_mtime = song_latest_mtime

        if not songs_out:
            continue

        songs_out.sort(key=lambda s: s["updated_at"], reverse=True)
        cover_previews = [s["cover_url"] for s in songs_out if s["cover_url"]][:4]

        artists_out.append(
            {
                "folder": artist_dir.name,
                "name": artist_display,
                "photo_url": artist_photo_url or (cover_previews[0] if cover_previews else None),
                "cover_previews": cover_previews,
                "song_count": len(songs_out),
                "track_count": artist_tracks_count,
                "total_bytes": artist_bytes,
                "updated_at": artist_latest_mtime,
                "songs": songs_out,
            }
        )
        total_songs += len(songs_out)
        total_tracks += artist_tracks_count
        total_bytes += artist_bytes

    artists_out.sort(key=lambda a: a["updated_at"], reverse=True)
    return {
        "downloads_dir": str(DOWNLOAD_DIR),
        "stats": {
            "artists": len(artists_out),
            "songs": total_songs,
            "tracks": total_tracks,
            "total_bytes": total_bytes,
        },
        "artists": artists_out,
    }


@app.on_event("startup")
async def on_startup():
    await asyncio.to_thread(migrate_flat_downloads)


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
        "device": "mps" if torch.backends.mps.is_available() else "cpu",
        "ffmpeg": shutil.which("ffmpeg") is not None,
        "deno": shutil.which("deno") is not None,
        "yt_dlp": True,
        "demucs_loaded": _demucs_model is not None,
        "downloads_dir": str(DOWNLOAD_DIR),
    }


@app.post("/api/info")
async def get_info(req: InfoRequest):
    video_id = extract_youtube_video_id(req.url)
    if not video_id:
        raise HTTPException(status_code=400, detail="La URL no parece un enlace válido de YouTube.")
    try:
        return await asyncio.to_thread(fetch_video_info_sync, video_id)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/lyrics")
async def get_lyrics(req: LyricsRequest):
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
async def start_convert(req: ConvertRequest):
    video_id = extract_youtube_video_id(req.url)
    if not video_id:
        raise HTTPException(status_code=400, detail="La URL no parece un enlace válido de YouTube.")

    job_id = uuid.uuid4().hex
    jobs[job_id] = {
        "status": "processing",
        "progress": 5,
        "stage": "Iniciando tarea...",
        "mode": req.mode,
        "format_type": req.format_type,
        "cache_hit": False,
        "updated_at": time.time(),
    }
    asyncio.create_task(run_job_async(job_id, req, video_id))
    return {"job_id": job_id, "status": "processing"}


@app.get("/api/status/{job_id}")
async def get_status(job_id: str):
    job = jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Tarea no encontrada.")
    return {
        "status": job["status"],
        "progress": job.get("progress", 0),
        "stage": job.get("stage", ""),
        "file": job.get("file"),
        "rel_path": job.get("rel_path"),
        "cover_url": job.get("cover_url"),
        "artist_folder": job.get("artist_folder"),
        "song_folder": job.get("song_folder"),
        "size_bytes": job.get("size_bytes"),
        "cache_hit": job.get("cache_hit", False),
        "device": job.get("device"),
        "error": job.get("error"),
    }


@app.get("/api/library")
async def get_library():
    return await asyncio.to_thread(build_drive_library)


@app.post("/api/library/refresh-art")
async def refresh_artwork(req: RefreshArtRequest):
    artist_dir = safe_resolve_under(DOWNLOAD_DIR, req.artist_folder)
    if not artist_dir.is_dir():
        raise HTTPException(status_code=404, detail="Carpeta de artista no encontrada.")

    def _refresh():
        artist_name = artist_dir.name
        am_path = artist_dir / "artist_meta.json"
        if am_path.exists():
            try:
                artist_name = json.loads(am_path.read_text(encoding="utf-8")).get("artist") or artist_name
            except Exception:
                pass

        if req.song_folder:
            song_dir = safe_resolve_under(artist_dir, req.song_folder)
            if not song_dir.is_dir():
                raise HTTPException(status_code=404, detail="Carpeta de canción no encontrada.")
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
            ensure_folder_artwork(artist_dir, song_dir, artist_name, song_title, video_id=video_id, force=True)
        else:
            photo_bytes, _ = fetch_artist_photo_info(artist_name)
            if photo_bytes:
                (artist_dir / "artist.jpg").write_bytes(photo_bytes)
                am_path.write_text(
                    json.dumps({"artist": artist_name, "photo_source": "deezer", "updated_at": time.time()}, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
            # Also refresh missing song covers inside this artist
            for sdir in artist_dir.iterdir():
                if sdir.is_dir() and not sdir.name.startswith("."):
                    sm_path = sdir / "song_meta.json"
                    stitle = sdir.name
                    vid = None
                    if sm_path.exists():
                        try:
                            sm = json.loads(sm_path.read_text(encoding="utf-8"))
                            stitle = sm.get("title") or stitle
                            vid = sm.get("video_id")
                        except Exception:
                            pass
                    ensure_folder_artwork(artist_dir, sdir, artist_name, stitle, video_id=vid, force=True)

    await asyncio.to_thread(_refresh)
    return {"status": "ok"}


def reembed_song_cover(song_dir: Path, cover_jpeg: bytes) -> int:
    updated = 0
    for f in song_dir.iterdir():
        if not f.is_file():
            continue
        ext = f.suffix.lower()
        try:
            if ext == ".m4a":
                audio = MP4(str(f))
                if audio.tags is None:
                    audio.add_tags()
                audio.tags["covr"] = [MP4Cover(cover_jpeg, imageformat=MP4Cover.FORMAT_JPEG)]
                audio.save()
                updated += 1
            elif ext == ".mp3":
                try:
                    tags = ID3(str(f))
                except ID3NoHeaderError:
                    tags = ID3()
                tags.delall("APIC")
                tags.add(APIC(encoding=3, mime="image/jpeg", type=3, desc="Cover", data=cover_jpeg))
                tags.save(str(f), v2_version=3)
                updated += 1
        except Exception as exc:
            logger.warning("Could not re-embed cover in %s: %s", f.name, exc)
    return updated


@app.post("/api/library/upload-art")
async def upload_custom_artwork(req: UploadArtRequest):
    import base64

    artist_dir = safe_resolve_under(DOWNLOAD_DIR, req.artist_folder)
    if not artist_dir.is_dir():
        raise HTTPException(status_code=404, detail="Carpeta de artista no encontrada.")

    raw_b64 = req.image_data_url.split(",", 1)[-1].strip()
    try:
        raw_bytes = base64.b64decode(raw_b64)
    except Exception:
        raise HTTPException(status_code=400, detail="Imagen inválida.")

    is_portrait = req.song_folder is None
    square_jpeg = to_square_jpeg(raw_bytes, max_size=1200, portrait=is_portrait)
    if not square_jpeg:
        raise HTTPException(status_code=400, detail="No se pudo procesar la imagen (usa JPG, PNG o WebP de al menos 180px).")

    def _save():
        if req.song_folder:
            song_dir = safe_resolve_under(artist_dir, req.song_folder)
            if not song_dir.is_dir():
                raise HTTPException(status_code=404, detail="Carpeta de canción no encontrada.")
            (song_dir / "cover.jpg").write_bytes(square_jpeg)
            sm_path = song_dir / "song_meta.json"
            meta = {}
            if sm_path.exists():
                try:
                    meta = json.loads(sm_path.read_text(encoding="utf-8"))
                except Exception:
                    meta = {}
            meta["cover_source"] = "custom"
            meta["updated_at"] = time.time()
            sm_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
            count = reembed_song_cover(song_dir, square_jpeg)
            return {"status": "ok", "target": "song", "embedded_tracks": count}

        (artist_dir / "artist.jpg").write_bytes(square_jpeg)
        am_path = artist_dir / "artist_meta.json"
        meta = {}
        if am_path.exists():
            try:
                meta = json.loads(am_path.read_text(encoding="utf-8"))
            except Exception:
                meta = {}
        meta["photo_source"] = "custom"
        meta["updated_at"] = time.time()
        am_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        return {"status": "ok", "target": "artist"}

    return await asyncio.to_thread(_save)


@app.get("/api/media/{filepath:path}")
async def serve_media(filepath: str):
    target = safe_resolve_under(DOWNLOAD_DIR, filepath)
    if not target.is_file() or target.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp"):
        raise HTTPException(status_code=404, detail="Imagen no encontrada.")
    media_type = "image/png" if target.suffix.lower() == ".png" else "image/jpeg"
    return FileResponse(path=str(target), media_type=media_type)


@app.get("/api/download/{filepath:path}")
async def download_file(filepath: str, inline: bool = Query(default=False)):
    target = safe_resolve_under(DOWNLOAD_DIR, filepath)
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
async def list_files():
    lib = await asyncio.to_thread(build_drive_library)
    flat = []
    for artist in lib["artists"]:
        for song in artist["songs"]:
            for track in song["tracks"]:
                flat.append(track)
    flat.sort(key=lambda x: x["modified_at"], reverse=True)
    return {"downloads_dir": str(DOWNLOAD_DIR), "files": flat[:40]}


@app.post("/api/reveal/{filepath:path}")
async def reveal_in_finder(filepath: str):
    target = safe_resolve_under(DOWNLOAD_DIR, filepath)
    if not target.exists():
        raise HTTPException(status_code=404, detail="Ruta no encontrada.")
    if target.is_dir():
        subprocess.Popen(["open", str(target)])
    else:
        subprocess.Popen(["open", "-R", str(target)])
    return {"status": "ok"}


@app.post("/api/open-folder")
async def open_downloads_folder():
    subprocess.Popen(["open", str(DOWNLOAD_DIR)])
    return {"status": "ok", "path": str(DOWNLOAD_DIR)}


@app.delete("/api/files/{filepath:path}")
async def delete_file(filepath: str):
    target = safe_resolve_under(DOWNLOAD_DIR, filepath)
    if not target.is_file():
        raise HTTPException(status_code=404, detail="Archivo no encontrado.")
    parent_song = target.parent
    parent_artist = parent_song.parent
    target.unlink()

    # Clean empty song/artist folders when no media files remain
    if parent_song != DOWNLOAD_DIR and parent_song.is_dir():
        has_media = any(f.is_file() and f.suffix.lower() in MEDIA_EXTENSIONS for f in parent_song.iterdir())
        if not has_media:
            shutil.rmtree(parent_song, ignore_errors=True)
            if parent_artist != DOWNLOAD_DIR and parent_artist.is_dir():
                has_songs = any(d.is_dir() and not d.name.startswith(".") for d in parent_artist.iterdir())
                if not has_songs:
                    shutil.rmtree(parent_artist, ignore_errors=True)

    return {"status": "deleted", "file": filepath}

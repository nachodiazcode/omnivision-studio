import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient
from mutagen.mp4 import MP4

import app as omni


client = TestClient(omni.app)


def test_extract_youtube_video_id():
    assert omni.extract_youtube_video_id("https://www.youtube.com/watch?v=-PEB6UfL0Qk") == "-PEB6UfL0Qk"
    assert omni.extract_youtube_video_id("https://youtu.be/sQ5CFFey1g0?t=12") == "sQ5CFFey1g0"
    assert omni.extract_youtube_video_id("https://music.youtube.com/watch?v=dQw4w9WgXcQ") == "dQw4w9WgXcQ"
    assert omni.extract_youtube_video_id("https://example.com/watch?v=dQw4w9WgXcQ") is None
    assert omni.extract_youtube_video_id("http://127.0.0.1:8000/api/health") is None


def test_parse_clean_artist_title():
    artist, title = omni.parse_clean_artist_title("El Jefe De Jefes", "Alvaro Henriquez - Topic")
    assert artist == "Alvaro Henriquez"
    assert title == "El Jefe De Jefes"

    artist2, title2 = omni.parse_clean_artist_title("Los Tres - INRI (Official Video)", "LosTresVEVO")
    assert artist2 == "Los Tres"
    assert title2 == "INRI"


def test_health_and_index():
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["ffmpeg"] is True
    assert body["deno"] is True

    home = client.get("/")
    assert home.status_code == 200
    assert "Mi Biblioteca" in home.text
    assert "Estudio Backing Track" in home.text
    assert "Visión Multimodal con Gemini" not in home.text
    assert "Apple Music" not in home.text
    assert "Mi Drive" not in home.text


def test_path_traversal_blocked():
    for bad in ("..%2Fapp.py", "Los%20Tres/../../app.py", "/etc/passwd"):
        r = client.get(f"/api/download/{bad}")
        assert r.status_code in (400, 404)


def test_accent_insensitive_artist_folder_dedup(tmp_path):
    f1 = omni.resolve_or_create_folder(tmp_path, "Alvaro Henriquez")
    f2 = omni.resolve_or_create_folder(tmp_path, "Álvaro Henríquez")
    assert f1 == f2


def test_cached_stems_drive_folders_and_library_tree(tmp_path, monkeypatch):
    monkeypatch.setattr(omni, "DOWNLOAD_DIR", tmp_path / "downloads")
    monkeypatch.setattr(omni, "STEM_CACHE_DIR", tmp_path / "cache")
    omni.DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)
    omni.STEM_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    vid = "test1234567"
    cache_dir = omni.STEM_CACHE_DIR / vid
    cache_dir.mkdir(parents=True)
    sr = 44100
    t = np.linspace(0, 0.5, int(sr * 0.5), endpoint=False, dtype=np.float32)

    stems = {
        "drums": np.stack([0.1 * np.sin(2 * np.pi * 100 * t)] * 2),
        "bass": np.stack([0.1 * np.sin(2 * np.pi * 80 * t)] * 2),
        "other": np.zeros((2, len(t)), dtype=np.float32),
        "vocals": np.stack([0.2 * np.sin(2 * np.pi * 440 * t)] * 2),
        "guitar": np.stack([0.3 * np.sin(2 * np.pi * 330 * t)] * 2),
        "piano": np.zeros((2, len(t)), dtype=np.float32),
    }
    for name, arr in stems.items():
        sf.write(str(cache_dir / f"{name}.wav"), arr.T, sr, subtype="FLOAT")
    (cache_dir / "meta.json").write_text(
        json.dumps({"sources": list(stems.keys()), "sample_rate": sr, "device": "mps"}),
        encoding="utf-8",
    )

    with (
        patch.object(omni, "fetch_official_cover_info", return_value=(None, "none", None)),
        patch.object(omni, "fetch_artist_photo_info", return_value=(None, None)),
    ):
        req1 = omni.ConvertRequest(
            url=f"https://www.youtube.com/watch?v={vid}",
            format_type="m4a",
            mode="guitar_backing",
            custom_title="INRI",
            custom_artist="Los Tres",
            custom_lyrics="Letra de prueba\nSegunda línea",
        )
        omni.jobs["j1"] = {"status": "processing"}
        res1 = omni.convert_sync("j1", req1, vid)
        assert res1["cache_hit"] is True
        assert res1["artist_folder"] == "Los Tres"
        assert res1["song_folder"] == "INRI"
        m4a_path = omni.DOWNLOAD_DIR / res1["rel_path"]
        assert m4a_path.exists()
        tags = MP4(str(m4a_path)).tags
        assert tags["\xa9nam"] == ["INRI (Guitar Backing Track)"]
        assert tags["\xa9ART"] == ["Los Tres"]
        assert tags["\xa9lyr"] == ["Letra de prueba\nSegunda línea"]

        req2 = omni.ConvertRequest(
            url=f"https://www.youtube.com/watch?v={vid}",
            format_type="wav",
            mode="instrumental_no_guitar",
            custom_title="INRI",
            custom_artist="Los Tres",
        )
        omni.jobs["j2"] = {"status": "processing"}
        res2 = omni.convert_sync("j2", req2, vid)
        wav_data, out_sr = sf.read(str(omni.DOWNLOAD_DIR / res2["rel_path"]), dtype="float32")
        assert out_sr == sr
        assert np.allclose(wav_data, (stems["drums"] + stems["bass"]).T, atol=1e-4)

        req3 = omni.ConvertRequest(
            url=f"https://www.youtube.com/watch?v={vid}",
            format_type="wav",
            mode="solo_vocals",
            custom_title="INRI",
            custom_artist="Los Tres",
        )
        omni.jobs["j3"] = {"status": "processing"}
        res3 = omni.convert_sync("j3", req3, vid)
        vox_data, _ = sf.read(str(omni.DOWNLOAD_DIR / res3["rel_path"]), dtype="float32")
        assert np.allclose(vox_data, stems["vocals"].T, atol=1e-4)

        lib = omni.build_drive_library()
        assert lib["stats"]["artists"] == 1
        assert lib["stats"]["songs"] == 1
        assert lib["stats"]["tracks"] == 3
        assert lib["artists"][0]["name"] == "Los Tres"
        assert lib["artists"][0]["songs"][0]["title"] == "INRI"
        assert set(lib["artists"][0]["songs"][0]["modes"]) == {
            "guitar_backing",
            "instrumental_no_guitar",
            "solo_vocals",
        }

        # Test custom cover upload and M4A re-embedding
        import base64
        import io
        from PIL import Image

        buf = io.BytesIO()
        Image.new("RGB", (300, 300), color=(40, 80, 160)).save(buf, format="JPEG")
        b64 = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
        up = client.post(
            "/api/library/upload-art",
            json={"artist_folder": "Los Tres", "song_folder": "INRI", "image_data_url": b64},
        )
        assert up.status_code == 200
        assert up.json()["embedded_tracks"] == 1
        assert (omni.DOWNLOAD_DIR / "Los Tres" / "INRI" / "cover.jpg").exists()
        assert "covr" in MP4(str(m4a_path)).tags

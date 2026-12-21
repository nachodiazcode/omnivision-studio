import base64
import io
import json
from unittest.mock import patch

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient
from mutagen.mp4 import MP4
from PIL import Image

import app as omni


client = TestClient(omni.app)


def _make_jpeg_bytes(color=(40, 80, 160), size=(300, 300)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color=color).save(buf, format="JPEG")
    return buf.getvalue()


def _register_and_auth(test_client, username="nacho", password="secretpassword123", display_name="Nacho"):
    resp = test_client.post(
        "/api/auth/register",
        json={"username": username, "password": password, "display_name": display_name},
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    token = data["access_token"]
    return {"Authorization": f"Bearer {token}"}, data["user"], token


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


def test_health_and_clean_branding():
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["auth_required"] is True
    assert body["ffmpeg"] is True
    assert body["deno"] is True
    assert "device" not in body
    assert "downloads_dir" not in body

    home = client.get("/")
    assert home.status_code == 200
    text = home.text
    assert "Mi Biblioteca" in text
    assert "Estudio Backing Track" in text
    assert "JWT" in text
    for forbidden in ("Spotify", "spotify", "Apple Music", "Apple", "apple", "GPU M1", "GPU Local (MPS)", "MPS", "Mi Drive", "Visión Multimodal con Gemini", "Finder", ">memory<"):
        assert forbidden not in text, f"Forbidden string found in UI: {forbidden}"


def test_jwt_auth_and_private_isolation(tmp_path, monkeypatch):
    monkeypatch.setattr(omni, "DOWNLOAD_DIR", tmp_path / "downloads")
    monkeypatch.setattr(omni, "AUTH_DATA_DIR", tmp_path / "data")
    omni.DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)
    omni.AUTH_DATA_DIR.mkdir(parents=True, exist_ok=True)

    c_anon = TestClient(omni.app)

    # Unauthenticated requests must be rejected with 401
    assert c_anon.get("/api/library").status_code == 401
    assert c_anon.get("/api/files").status_code == 401
    assert c_anon.get("/api/auth/me").status_code == 401
    assert c_anon.get("/api/download/Los%20Tres/test.m4a").status_code == 401
    assert c_anon.post("/api/convert", json={"url": "https://www.youtube.com/watch?v=-PEB6UfL0Qk"}).status_code == 401

    st = c_anon.get("/api/auth/status").json()
    assert st["has_users"] is False
    assert st["authenticated"] is False

    # Register owner (User 1)
    c1 = TestClient(omni.app)
    h1, u1, tok1 = _register_and_auth(c1, username="ignacio", password="my-secure-password")
    assert u1["is_owner"] is True
    assert c1.get("/api/auth/me", headers=h1).status_code == 200
    assert c1.get("/api/library", headers=h1).status_code == 200

    # Place a private track in User 1's vault
    song_dir = omni.DOWNLOAD_DIR / "Los Tres" / "Los Tres" / "Flores Secas"
    song_dir.mkdir(parents=True)
    (song_dir / "Los Tres - Flores Secas.m4a").write_bytes(b"fake-m4a-data")
    assert c1.get("/api/library", headers=h1).json()["stats"]["tracks"] == 1

    # Wrong password rejected
    assert c_anon.post("/api/auth/login", json={"username": "ignacio", "password": "wrong"}).status_code == 401

    # Valid login works
    login_resp = c_anon.post("/api/auth/login", json={"username": "ignacio", "password": "my-secure-password"})
    assert login_resp.status_code == 200
    assert login_resp.json()["access_token"]

    # Register second user -> completely isolated empty vault!
    c2 = TestClient(omni.app)
    h2, u2, _ = _register_and_auth(c2, username="invitado", password="another-password")
    assert u2["is_owner"] is False
    assert c2.get("/api/library", headers=h2).json()["stats"]["tracks"] == 0
    # User 2 cannot download User 1's file
    assert c2.get("/api/download/Los%20Tres/Los%20Tres/Flores%20Secas/Los%20Tres%20-%20Flores%20Secas.m4a", headers=h2).status_code == 404

    # Path traversal blocked even when authenticated
    for bad in ("..%2Fapp.py", "Los%20Tres/../../app.py", "/etc/passwd"):
        r = c1.get(f"/api/download/{bad}", headers=h1)
        assert r.status_code in (400, 404)

    # Logout clears cookie
    c1.post("/api/auth/logout")
    assert c1.get("/api/library").status_code == 401


def test_accent_insensitive_artist_folder_dedup(tmp_path):
    f1 = omni.resolve_or_create_folder(tmp_path, "Alvaro Henriquez")
    f2 = omni.resolve_or_create_folder(tmp_path, "Álvaro Henríquez")
    assert f1 == f2


def test_cached_stems_album_folders_and_library_tree(tmp_path, monkeypatch):
    monkeypatch.setattr(omni, "DOWNLOAD_DIR", tmp_path / "downloads")
    monkeypatch.setattr(omni, "AUTH_DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(omni, "STEM_CACHE_DIR", tmp_path / "cache")
    omni.DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)
    omni.AUTH_DATA_DIR.mkdir(parents=True, exist_ok=True)
    omni.STEM_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    c = TestClient(omni.app)
    headers, _, _ = _register_and_auth(c, username="owner", password="ownerpassword")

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
        json.dumps({"sources": list(stems.keys()), "sample_rate": sr, "device": "cpu"}),
        encoding="utf-8",
    )

    mock_album_info = {
        "album": "XCLNT",
        "year": 2026,
        "cover_bytes": None,
        "cover_source": "none",
        "cover_url": None,
    }

    with (
        patch.object(omni, "fetch_official_album_info", return_value=mock_album_info),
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
        assert res1["album_folder"] == "XCLNT"
        assert res1["song_folder"] == "INRI"
        m4a_path = omni.DOWNLOAD_DIR / res1["rel_path"]
        assert m4a_path.exists()
        tags = MP4(str(m4a_path)).tags
        assert tags["\xa9nam"] == ["INRI (Guitar Backing Track)"]
        assert tags["\xa9ART"] == ["Los Tres"]
        assert tags["\xa9alb"] == ["XCLNT"]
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

        lib = omni.build_library_tree()
        assert lib["stats"]["artists"] == 1
        assert lib["stats"]["albums"] == 1
        assert lib["stats"]["songs"] == 1
        assert lib["stats"]["tracks"] == 3
        album_node = lib["artists"][0]["albums"][0]
        assert album_node["name"] == "XCLNT"
        assert album_node["year"] == 2026
        assert album_node["songs"][0]["title"] == "INRI"
        assert set(album_node["modes"]) == {
            "guitar_backing",
            "instrumental_no_guitar",
            "solo_vocals",
        }

        # Test custom album cover upload and M4A re-embedding (authenticated)
        b64 = "data:image/jpeg;base64," + base64.b64encode(_make_jpeg_bytes()).decode()
        up = c.post(
            "/api/library/upload-art",
            headers=headers,
            json={"artist_folder": "Los Tres", "album_folder": "XCLNT", "image_data_url": b64},
        )
        assert up.status_code == 200
        assert up.json()["embedded_tracks"] == 1
        assert (omni.DOWNLOAD_DIR / "Los Tres" / "XCLNT" / "cover.jpg").exists()
        assert "covr" in MP4(str(m4a_path)).tags

        # Test animated cover.mp4 detection, protected serving, AND migration safety!
        anim_path = omni.DOWNLOAD_DIR / "Los Tres" / "XCLNT" / "cover.mp4"
        anim_path.write_bytes(b"\x00\x00\x00\x18ftypmp42")
        omni.migrate_downloads_to_albums()  # Must NOT migrate or delete songs when cover.mp4 exists!
        assert m4a_path.exists()
        assert anim_path.exists()
        lib_anim = omni.build_library_tree()
        anim_url = lib_anim["artists"][0]["albums"][0]["animated_cover_url"]
        assert anim_url and "cover.mp4" in anim_url
        media_resp = c.get(anim_url.split("?")[0], headers=headers)
        assert media_resp.status_code == 200
        assert media_resp.headers["content-type"].startswith("video/mp4")

        # Test embedded track lyrics endpoint & private favorites toggle
        lyr_resp = c.get(f"/api/track-lyrics/{res1['rel_path']}", headers=headers)
        assert lyr_resp.status_code == 200
        assert lyr_resp.json()["status"] == "success"
        assert "Letra de prueba" in lyr_resp.json()["lyrics"]

        fav_on = c.post("/api/favorites/toggle", headers=headers, json={"rel_path": res1["rel_path"]})
        assert fav_on.status_code == 200
        assert fav_on.json()["liked"] is True
        assert res1["rel_path"] in fav_on.json()["favorites"]
        assert c.get("/api/favorites", headers=headers).json()["favorites"] == [res1["rel_path"]]

        fav_off = c.post("/api/favorites/toggle", headers=headers, json={"rel_path": res1["rel_path"]})
        assert fav_off.json()["liked"] is False
        assert fav_off.json()["favorites"] == []


def test_migrate_legacy_two_level_preserves_custom_album_cover(tmp_path, monkeypatch):
    monkeypatch.setattr(omni, "DOWNLOAD_DIR", tmp_path / "downloads")
    omni.DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)

    artist_dir = omni.DOWNLOAD_DIR / "Los Tres"
    song_a = artist_dir / "Flores Secas"
    song_b = artist_dir / "Un Amor Violento"
    song_a.mkdir(parents=True)
    song_b.mkdir(parents=True)

    itunes_jpg = _make_jpeg_bytes(color=(180, 30, 30))
    custom_jpg = _make_jpeg_bytes(color=(30, 120, 220))

    sr = 22050
    silence = np.zeros((2205, 2), dtype=np.float32)
    sf.write(str(song_a / "Los Tres - Flores Secas.wav"), silence, sr)
    sf.write(str(song_b / "Los Tres - Un Amor Violento.wav"), silence, sr)

    (song_a / "cover.jpg").write_bytes(itunes_jpg)
    (song_a / "song_meta.json").write_text(json.dumps({"title": "Flores Secas", "cover_source": "itunes"}), encoding="utf-8")

    (song_b / "cover.jpg").write_bytes(custom_jpg)
    (song_b / "song_meta.json").write_text(json.dumps({"title": "Un Amor Violento", "cover_source": "custom"}), encoding="utf-8")

    def fake_album_info(artist, title, video_id=None, download_cover=True):
        return {
            "album": "Los Tres",
            "year": 1991,
            "cover_bytes": itunes_jpg if download_cover else None,
            "cover_source": "itunes",
            "cover_url": "https://example.com/cover.jpg",
        }

    with (
        patch.object(omni, "fetch_official_album_info", side_effect=fake_album_info),
        patch.object(omni, "fetch_artist_photo_info", return_value=(None, None)),
    ):
        omni.migrate_downloads_to_albums()

    album_dir = artist_dir / "Los Tres"
    assert (album_dir / "Flores Secas" / "Los Tres - Flores Secas.wav").exists()
    assert (album_dir / "Un Amor Violento" / "Los Tres - Un Amor Violento.wav").exists()
    assert not song_a.exists()
    assert not song_b.exists()
    assert (album_dir / "cover.jpg").read_bytes() == custom_jpg
    meta = json.loads((album_dir / "album_meta.json").read_text(encoding="utf-8"))
    assert meta["year"] == 1991
    assert meta["cover_source"] == "custom"

    lib = omni.build_library_tree()
    assert lib["stats"]["artists"] == 1
    assert lib["stats"]["albums"] == 1
    assert lib["stats"]["songs"] == 2
    assert lib["stats"]["tracks"] == 2

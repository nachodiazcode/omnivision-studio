# OmniVision Studio

Aplicación web de estudio musical para descargar audio/video de YouTube con **carátula HD + letra automática (LRCLIB)**, generar **Backing Tracks** con **Demucs 6-Stem (`htdemucs_6s`)** y organizar tu **Biblioteca Musical** privada por **Artista › Álbum › Canciones**, protegida con autenticación **JWT**.

## Funciones principales

- **Acceso privado con JWT:** registro e inicio de sesión con contraseñas cifradas (PBKDF2-HMAC-SHA256) y sesiones protegidas mediante JSON Web Tokens (`Authorization: Bearer` + cookie `HttpOnly`). Tus descargas, pistas y carátulas solo son visibles al iniciar sesión.
- **Estudio Backing Track (Demucs 6-Stem):**
  - **Guitar Backing Track (Sin Guitarra)** — conserva voz, batería, bajo, piano y otros.
  - **Sin Guitarra ni Voz** — base instrumental pura.
  - **Solo Guitarra** — guitarra aislada para estudiar acordes y solos.
  - **Solo Voz** — pista vocal aislada (a capella).
  - **Versión Completa (Original)** — descarga directa en `.M4A HD` o `.WAV 24-bit`.
- **Caché inteligente de stems:** la primera separación guarda los stems localmente; generar modos adicionales o cambiar de formato toma solo ~2 segundos.
- **Mi Biblioteca ordenada por Álbum:**
  - Jerarquía `Artista › Álbum (año y carátula HD o animada en bucle MP4) › Canciones y Pistas`.
  - Formatos `.m4a` AAC 256 kbps (con carátula `covr`, álbum y letra incrustada), `.wav` 24-bit, `.mp3` 320 kbps y `.mp4`.
  - Reproductor de práctica integrado (`-5s`, `+5s`, velocidad `0.75x / 0.85x / 1x` sin cambiar tono, bucle infinito).

## Ejecución local

```bash
./Iniciar\ OmniVision.command
```

O manualmente:

```bash
.venv/bin/uvicorn app:app --host 127.0.0.1 --port 8000
```

Abre `http://127.0.0.1:8000` en tu navegador y crea tu cuenta privada en el primer inicio.

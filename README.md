# OmniVision Studio (Mac M1 Local)

App local para descargar canciones de YouTube con **carátula cuadrada HD + letra automática (LRCLIB)** y generar **Guitar Backing Tracks** usando **Demucs 6-Stem (`htdemucs_6s`)** en la GPU de Apple Silicon (MPS), sin límites ni bloqueos anti-bot.

## Cómo abrirla

Haz doble clic en **`Iniciar OmniVision.command`** (o ejecuta desde terminal):

```bash
cd /Users/nachodiaz/.gemini/antigravity/scratch/omnivision-studio
./"Iniciar OmniVision.command"
```

Se abrirá automáticamente en `http://127.0.0.1:8000`.

## Qué incluye
- **Sin Guitarra (Guitar Backing Track):** mantiene voz, batería, bajo, piano y otros.
- **Sin Guitarra ni Voz:** base rítmica pura (batería, bajo y teclado/otros).
- **Solo Guitarra Aislada:** guitarra separada para sacar riffs y acordes.
- **Caché inteligente de stems:** la primera separación toma ~1 min en M1; luego cambiar de modo o de `.m4a` a `.wav` toma ~2 s.
- **Formatos:** `.m4a` AAC 256 kbps (con carátula HD `covr` y letra `©lyr` para Apple Music), `.wav` 24-bit para DAW, `.mp3` 320 kbps y `.mp4`.
- **Reproductor integrado + botón «Mostrar en Finder»** para arrastrar directo a Apple Music o tu DAW.

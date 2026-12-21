import type { Config } from "@netlify/functions";

const YOUTUBE_HOSTS = new Set([
  "youtube.com",
  "www.youtube.com",
  "m.youtube.com",
  "music.youtube.com",
  "youtu.be",
  "www.youtu.be",
]);
const VIDEO_ID_RE = /^[A-Za-z0-9_-]{11}$/;

function extractVideoId(rawUrl: string): string | null {
  const text = (rawUrl || "").trim();
  if (!text) return null;
  if (VIDEO_ID_RE.test(text)) return text;
  let parsed: URL;
  try {
    parsed = new URL(text);
  } catch {
    return null;
  }
  if (parsed.protocol !== "http:" && parsed.protocol !== "https:") return null;
  const host = parsed.hostname.toLowerCase();
  if (!YOUTUBE_HOSTS.has(host)) return null;

  const parts = parsed.pathname.split("/").filter(Boolean);
  let candidate: string | null = null;
  if (host === "youtu.be" || host === "www.youtu.be") {
    candidate = parts[0] || null;
  } else if (parsed.pathname === "/watch") {
    candidate = parsed.searchParams.get("v");
  } else if (parts.length >= 2 && ["shorts", "embed", "live", "v"].includes(parts[0])) {
    candidate = parts[1];
  }
  return candidate && VIDEO_ID_RE.test(candidate) ? candidate : null;
}

function stripAccents(text: string): string {
  return (text || "").normalize("NFKD").replace(/[\u0300-\u036f]/g, "");
}

function normKey(text: string): string {
  return stripAccents(text).toLowerCase().replace(/[^a-z0-9]+/g, " ").trim();
}

function cleanChannel(raw: string): string {
  const cleaned = (raw || "")
    .replace(/\s*-\s*Topic$/i, "")
    .replace(/\s*Official\s*Artist\s*Channel$/i, "")
    .replace(/VEVO$/i, "")
    .trim();
  return cleaned || "Desconocido";
}

function cleanTitle(raw: string): string {
  const cleaned = (raw || "")
    .replace(
      /\s*[\(\[]\s*(official\s*(music\s*)?video|official\s*audio|lyric\s*video|lyrics?|4k\s*remaster|hd|hq|remastered(\s*\d{4})?|audio|video\s*oficial|letra|en\s*vivo|live)\s*[\)\]]/gi,
      ""
    )
    .replace(/\s+/g, " ")
    .trim();
  return cleaned || (raw || "").trim();
}

function parseArtistTitle(rawTitle: string, rawChannel: string): { artist: string; title: string } {
  const full = cleanTitle(rawTitle);
  const channel = cleanChannel(rawChannel);
  const match = full.match(/^(.+?)\s+[-–—]\s+(.+)$/);
  if (match && match[1].trim() && match[2].trim()) {
    return { artist: match[1].trim(), title: cleanTitle(match[2].trim()) };
  }
  return { artist: channel, title: full || "Sin título" };
}

function formatDuration(seconds: number): string {
  if (!seconds || seconds <= 0) return "--:--";
  const total = Math.round(seconds);
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = total % 60;
  if (h > 0) return `${h}:${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
  return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
}

function formatViews(val: string | number | undefined): string {
  const n = Number(val);
  if (!Number.isFinite(n) || n <= 0) return "—";
  return Math.round(n).toString().replace(/\B(?=(\d{3})+(?!\d))/g, ".");
}

async function fetchArtistPhotoUrl(artist: string): Promise<string | null> {
  const cleanA = cleanChannel(artist);
  const targetNorm = normKey(cleanA);
  if (!targetNorm || targetNorm === "desconocido" || targetNorm === "youtube") return null;

  const skipWords = ["(album)", "(álbum)", "(cancion)", "(canción)", "(song)", "(discografia)", "(discografía)", "(disambiguation)"];
  const musicHints = ["cantante", "musico", "banda", "grupo", "rock", "guitarrista", "compositor", "singer", "musician", "band", "guitarist", "songwriter"];

  for (const [lang, suffix] of [["es", "musica"], ["en", "musician band"]] as const) {
    try {
      const qs = new URLSearchParams({
        action: "query",
        generator: "search",
        gsrsearch: `${cleanA} ${suffix}`,
        gsrlimit: "5",
        prop: "pageimages|extracts",
        piprop: "thumbnail",
        pithumbsize: "960",
        exintro: "1",
        explaintext: "1",
        exsentences: "2",
        format: "json",
      });
      const resp = await fetch(`https://${lang}.wikipedia.org/w/api.php?${qs}`, {
        headers: { "User-Agent": "OmniVisionStudio/2.2" },
        signal: AbortSignal.timeout(4000),
      });
      if (!resp.ok) continue;
      const data = await resp.json();
      const pages = Object.values((data?.query?.pages || {}) as Record<string, any>).sort(
        (a, b) => (a.index ?? 99) - (b.index ?? 99)
      );
      for (const p of pages) {
        const ptitle = String(p.title || "").trim();
        const low = ptitle.toLowerCase();
        if (skipWords.some((w) => low.includes(w))) continue;
        const pnorm = normKey(ptitle.replace(/\s*\([^)]*\)\s*$/, ""));
        if (pnorm !== targetNorm) continue;
        const extractLow = stripAccents(String(p.extract || "")).toLowerCase();
        if (!musicHints.some((h) => extractLow.includes(h))) continue;
        const src = p.thumbnail?.source;
        if (src && !String(src).toLowerCase().endsWith(".svg")) return src;
      }
    } catch {
      // continue to fallback
    }
  }

  try {
    const qs = new URLSearchParams({ q: cleanA, limit: "3" });
    const resp = await fetch(`https://api.deezer.com/search/artist?${qs}`, {
      signal: AbortSignal.timeout(3500),
    });
    if (resp.ok) {
      const data = await resp.json();
      for (const item of data?.data || []) {
        const cn = normKey(item.name || "");
        if (cn && (cn === targetNorm || cn.includes(targetNorm) || targetNorm.includes(cn))) {
          const pic = item.picture_xl || item.picture_big;
          if (pic && !String(pic).includes("default")) return pic;
        }
      }
    }
  } catch {
    // ignore
  }
  return null;
}

async function scrapeWatchMetadata(canonicalUrl: string): Promise<{ durationSeconds: number; viewCount: string; author?: string; title?: string }> {
  try {
    const resp = await fetch(canonicalUrl, {
      headers: {
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
        "Accept-Language": "es-CL,es;q=0.9,en;q=0.8",
      },
      signal: AbortSignal.timeout(6000),
    });
    if (!resp.ok) return { durationSeconds: 0, viewCount: "—" };
    const html = await resp.text();
    const lenMatch = html.match(/"lengthSeconds":"(\d+)"/);
    const viewMatch = html.match(/"viewCount":"(\d+)"/);
    return {
      durationSeconds: lenMatch ? Number(lenMatch[1]) : 0,
      viewCount: viewMatch ? formatViews(viewMatch[1]) : "—",
    };
  } catch {
    return { durationSeconds: 0, viewCount: "—" };
  }
}

async function fetchAlbumMeta(artist: string, title: string): Promise<{ album: string; year: number | null; coverUrl: string | null }> {
  const compWords = ["grandes exitos", "greatest hits", "best of", "lo mejor", "esenciales", "antologia", "unplugged", "en vivo", "live", "hits", "collection", "essentials", "exitos", "acustico", "box set", "recopilacion", "viajando", "tributo", "karaoke"];
  const an = normKey(artist);
  const tn = normKey(title);
  try {
    const qs = new URLSearchParams({ term: `${artist} ${title}`, entity: "song", limit: "12" });
    const resp = await fetch(`https://itunes.apple.com/search?${qs}`, { signal: AbortSignal.timeout(4500) });
    if (resp.ok) {
      const data = await resp.json();
      const cands: Array<[number, number, number, number, string, number | null, string | null]> = [];
      for (const it of data?.results || []) {
        const ia = normKey(it.artistName || "");
        const itn = normKey(it.trackName || "");
        if (an && !(an.includes(ia) || ia.includes(an))) continue;
        if (!(tn.includes(itn) || itn.includes(tn))) continue;
        const rawAlb = String(it.collectionName || "").trim();
        if (!rawAlb) continue;
        const albN = normKey(rawAlb);
        const isComp = compWords.some((w) => albN.includes(w)) || ["en vivo", "live", "unplugged"].some((w) => itn.includes(w)) ? 1 : 0;
        const isSingle = albN.endsWith(" single") || albN.endsWith(" ep") ? 1 : 0;
        const y = Number(String(it.releaseDate || "").slice(0, 4)) || 9999;
        const cleanAlb = rawAlb.replace(/\s*-\s*(Single|EP)$/i, "").trim();
        const art = it.artworkUrl100 ? String(it.artworkUrl100).replace(/\d+x\d+bb/, "1000x1000bb") : null;
        cands.push([isComp, isSingle, y, rawAlb.length, cleanAlb, y < 9999 ? y : null, art]);
      }
      if (cands.length > 0) {
        cands.sort((a, b) => a[0] - b[0] || a[1] - b[1] || a[2] - b[2] || a[3] - b[3]);
        return { album: cands[0][4], year: cands[0][5], coverUrl: cands[0][6] };
      }
    }
  } catch {
    // ignore
  }
  return { album: title || "Sencillos", year: null, coverUrl: null };
}

export default async (req: Request) => {
  try {
    const body = await req.json().catch(() => ({}));
    const videoId = extractVideoId(String(body?.url || ""));
    if (!videoId) {
      return Response.json({ detail: "La URL no parece un enlace válido de YouTube." }, { status: 400 });
    }

    const canonicalUrl = `https://www.youtube.com/watch?v=${videoId}`;
    const oembedUrl = `https://www.youtube.com/oembed?${new URLSearchParams({ url: canonicalUrl, format: "json" })}`;

    const [oembedResp, scraped] = await Promise.all([
      fetch(oembedUrl, { signal: AbortSignal.timeout(8000) }),
      scrapeWatchMetadata(canonicalUrl),
    ]);

    if (!oembedResp.ok) {
      return Response.json(
        { detail: "No se encontró el video. Revisa que el enlace sea público y correcto." },
        { status: 400 }
      );
    }

    const oembed = await oembedResp.json();
    const rawTitle = String(oembed.title || `Video ${videoId}`);
    const rawAuthor = String(oembed.author_name || "YouTube");
    const { artist, title } = parseArtistTitle(rawTitle, rawAuthor);
    const [artistPhotoUrl, albumMeta] = await Promise.all([
      fetchArtistPhotoUrl(artist),
      fetchAlbumMeta(artist, title),
    ]);

    return Response.json({
      id: videoId,
      url: canonicalUrl,
      title: rawTitle,
      clean_title: title,
      clean_artist: artist,
      clean_album: albumMeta.album,
      album_year: albumMeta.year,
      album_cover_url: albumMeta.coverUrl,
      author: cleanChannel(rawAuthor),
      thumbnail: `https://i.ytimg.com/vi/${videoId}/hqdefault.jpg`,
      artist_photo_url: artistPhotoUrl,
      duration: formatDuration(scraped.durationSeconds),
      duration_seconds: scraped.durationSeconds,
      view_count: scraped.viewCount,
      resolutions: [],
      has_cached_stems: false,
    });
  } catch (err: any) {
    return Response.json(
      { detail: err?.message || "No se pudo obtener la información del video." },
      { status: 500 }
    );
  }
};

export const config: Config = {
  path: "/api/info",
  method: ["POST"],
};

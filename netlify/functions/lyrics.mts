import type { Config } from "@netlify/functions";

function stripAccents(text: string): string {
  return (text || "").normalize("NFKD").replace(/[\u0300-\u036f]/g, "");
}

function cleanChannel(raw: string): string {
  return (raw || "")
    .replace(/\s*-\s*Topic$/i, "")
    .replace(/\s*Official\s*Artist\s*Channel$/i, "")
    .replace(/VEVO$/i, "")
    .trim();
}

function cleanTitle(raw: string): string {
  return (raw || "")
    .replace(
      /\s*[\(\[]\s*(official\s*(music\s*)?video|official\s*audio|lyric\s*video|lyrics?|4k\s*remaster|hd|hq|remastered(\s*\d{4})?|audio|video\s*oficial|letra|en\s*vivo|live)\s*[\)\]]/gi,
      ""
    )
    .replace(/\s+/g, " ")
    .trim();
}

export default async (req: Request) => {
  try {
    const body = await req.json().catch(() => ({}));
    const title = cleanTitle(String(body?.title || ""));
    const artist = cleanChannel(String(body?.artist || ""));
    if (!title) {
      return Response.json({ status: "not_found", message: "Ingresa un título para buscar la letra." });
    }

    const queries: Array<Record<string, string>> = [];
    if (artist) {
      queries.push({ track_name: title, artist_name: artist });
      queries.push({ q: `${title} ${artist}` });
      const plainA = stripAccents(artist);
      const plainT = stripAccents(title);
      if (plainA !== artist || plainT !== title) {
        queries.push({ q: `${plainT} ${plainA}` });
      }
    }
    queries.push({ track_name: title });

    const artistNorm = stripAccents(artist).toLowerCase();
    const titleNorm = stripAccents(title).toLowerCase();

    for (const q of queries) {
      try {
        const resp = await fetch(`https://lrclib.net/api/search?${new URLSearchParams(q)}`, {
          signal: AbortSignal.timeout(7000),
        });
        if (!resp.ok) continue;
        const items = await resp.json();
        if (!Array.isArray(items) || items.length === 0) continue;

        const score = (item: any) => {
          const lyr = String(item?.plainLyrics || "").trim();
          if (!lyr) return 0;
          const ia = stripAccents(String(item?.artistName || "")).toLowerCase();
          const it = stripAccents(String(item?.trackName || "")).toLowerCase();
          let s = 1;
          if (artistNorm && (ia.includes(artistNorm) || artistNorm.includes(ia))) s += 4;
          if (titleNorm && (it.includes(titleNorm) || titleNorm.includes(it))) s += 2;
          return s;
        };

        items.sort((a, b) => score(b) - score(a));
        const best = items[0];
        const lyrics = String(best?.plainLyrics || "").trim();
        if (lyrics) {
          return Response.json({
            status: "success",
            lyrics,
            source: "LRCLIB",
            matched_artist: best.artistName,
            matched_track: best.trackName,
          });
        }
      } catch {
        // try next query
      }
    }

    return Response.json({
      status: "not_found",
      message: "No se encontró la letra automáticamente. Puedes pegarla manualmente.",
    });
  } catch {
    return Response.json({ status: "not_found", message: "Error buscando letra." });
  }
};

export const config: Config = {
  path: "/api/lyrics",
  method: ["POST"],
};

/* Serves static assets, adding HTTP Range support for /media/* so the demo video can seek. */
export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    const range = request.headers.get("range");
    if (!url.pathname.startsWith("/media/") || !range || request.method !== "GET") {
      const res = await env.ASSETS.fetch(request);
      if (!url.pathname.startsWith("/media/")) return res;
      const h = new Headers(res.headers);
      h.set("Accept-Ranges", "bytes");
      return new Response(res.body, { status: res.status, headers: h });
    }
    const full = await env.ASSETS.fetch(new Request(url.toString(), { method: "GET" }));
    if (!full.ok) return full;
    const buf = await full.arrayBuffer();
    const size = buf.byteLength;
    const m = /^bytes=(\d*)-(\d*)$/.exec(range.trim());
    if (!m || (m[1] === "" && m[2] === "")) {
      return new Response(null, { status: 416, headers: { "Content-Range": `bytes */${size}` } });
    }
    let start, end;
    if (m[1] === "") { start = Math.max(0, size - Number(m[2])); end = size - 1; }
    else { start = Number(m[1]); end = m[2] === "" ? size - 1 : Math.min(Number(m[2]), size - 1); }
    if (start > end || start >= size) {
      return new Response(null, { status: 416, headers: { "Content-Range": `bytes */${size}` } });
    }
    return new Response(buf.slice(start, end + 1), {
      status: 206,
      headers: {
        "Content-Type": full.headers.get("Content-Type") || "application/octet-stream",
        "Content-Range": `bytes ${start}-${end}/${size}`,
        "Content-Length": String(end - start + 1),
        "Accept-Ranges": "bytes",
        "Cache-Control": "public, max-age=86400",
      },
    });
  },
};

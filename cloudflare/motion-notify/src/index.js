/**
 * Relay Pi motion alerts to ntfy with JPEG attachment and Click URL.
 *
 * Secrets: PI_WEBHOOK_SECRET, NTFY_BASE, NTFY_TOPIC, NTFY_TOKEN (optional)
 */

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    const path = url.pathname.replace(/\/$/, "") || "/";
    const notifyPath = path === "/" || path === "/notify";
    if (request.method !== "POST" || !notifyPath) {
      if (request.method === "GET" && path === "/") {
        return new Response("cookie-finder motion-notify: POST / or /notify", {
          status: 200,
        });
      }
      return new Response("Not found", { status: 404 });
    }

    const auth = request.headers.get("Authorization") || "";
    const expected = env.PI_WEBHOOK_SECRET
      ? `Bearer ${env.PI_WEBHOOK_SECRET}`
      : "";
    if (!expected || auth !== expected) {
      return new Response("Unauthorized", { status: 401 });
    }

    let body;
    try {
      body = await request.json();
    } catch {
      return new Response("Invalid JSON", { status: 400 });
    }

    const message =
      typeof body.message === "string"
        ? body.message
        : "Movement detected";
    const clickUrl =
      typeof body.click_url === "string" ? body.click_url : "";
    const filename =
      typeof body.filename === "string"
        ? body.filename
        : "cookie-finder-motion.jpg";
    const b64 = body.thumbnail_jpeg_base64;
    if (typeof b64 !== "string" || !b64.length) {
      return new Response("thumbnail_jpeg_base64 required", { status: 400 });
    }

    let jpegBytes;
    try {
      const binary = atob(b64);
      jpegBytes = new Uint8Array(binary.length);
      for (let i = 0; i < binary.length; i++) {
        jpegBytes[i] = binary.charCodeAt(i);
      }
    } catch {
      return new Response("invalid base64", { status: 400 });
    }

    const ntfyBase = (env.NTFY_BASE || "https://ntfy.sh").replace(/\/$/, "");
    const topic = env.NTFY_TOPIC;
    if (!topic) {
      return new Response("NTFY_TOPIC not configured", { status: 500 });
    }

    const attachThumbnails = env.NTFY_ATTACH_THUMBNAILS === "1";
    const headers = {
      Title: "Cookie Finder",
      Message: message,
      Tags: "mouse,warning",
      Priority: "high",
    };
    if (clickUrl) {
      headers.Click = clickUrl;
      headers.Actions = `view, Open snapshots, ${clickUrl}, clear=true`;
    }
    if (env.NTFY_TOKEN) {
      headers.Authorization = `Bearer ${env.NTFY_TOKEN}`;
    }

  let ntfyBody = message;
  if (attachThumbnails) {
      headers.Filename = filename;
      ntfyBody = jpegBytes;
    }

    const ntfyResp = await fetch(`${ntfyBase}/${topic}`, {
      method: "POST",
      headers,
      body: ntfyBody,
    });

    if (!ntfyResp.ok) {
      const errText = await ntfyResp.text();
      return new Response(`ntfy error: ${ntfyResp.status} ${errText}`, {
        status: 502,
      });
    }

    return new Response(JSON.stringify({ status: "ok", message }), {
      status: 200,
      headers: { "Content-Type": "application/json" },
    });
  },
};
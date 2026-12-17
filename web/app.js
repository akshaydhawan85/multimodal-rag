(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  let cid = null, token = "";

  async function call(path, body, asBlob) {
    const headers = body ? { "Content-Type": "application/json" } : {};
    if (token) headers["Authorization"] = "Bearer " + token;
    const res = await fetch(path, { method: body ? "POST" : "GET", headers, body: body ? JSON.stringify(body) : undefined });
    if (res.status === 401) { $("token").hidden = false; throw new Error("This server needs an API token."); }
    if (asBlob && res.ok) return res.blob();
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.error || "Request failed (" + res.status + ")");
    return data;
  }
  const status = (m) => { $("status").textContent = m || ""; };
  const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text !== undefined) e.textContent = text; return e; };

  async function card(c) {
    const d = el("div", "card");
    if (c.media) {                                   // images are fetched with the token (if any) and shown from a blob URL
      try {
        const blob = await call("/api/media?" + new URLSearchParams({ collection_id: cid, doc_id: c.doc_id }), null, true);
        const img = el("img"); img.alt = c.title || c.path; img.src = URL.createObjectURL(blob); d.append(img);
      } catch (e) { /* the text caption still shows */ }
    }
    const meta = el("div", "meta"); meta.append(el("span", "tag", c.modality), document.createTextNode("[" + c.n + "] " + c.path + " · " + c.loc));
    d.append(meta, el("div", "snip", c.snippet));            // textContent only: never HTML
    return d;
  }

  async function show(who, text, cites) {
    const m = el("div", "msg"); m.append(el("div", "who", who), el("div", "text", text));
    if (cites && cites.length) {
      const grid = el("div", "cards");
      for (const c of cites) grid.append(await card(c));
      m.append(grid);
    }
    $("log").prepend(m);
  }

  $("ingest-btn").addEventListener("click", async () => {
    token = $("token").value.trim();
    const v = $("source").value.trim();
    if (!v) return status("Enter a folder path.");
    status("Ingesting…"); $("ingest-btn").disabled = true;
    try {
      const o = await call("/api/ingest", { path: v });
      cid = o.collection_id;
      const b = o.by_modality;
      let t = o.root + ": " + b.text + " text, " + b.table + " tables, " + b.image + " images (" + o.chunks + " chunks).";
      if (o.images_without_caption) t += " " + o.images_without_caption + " image(s) have no caption, so they can only be found by file name.";
      if (o.redactions) t += " " + o.redactions + " secret(s) redacted.";
      $("overview").textContent = t; $("overview").hidden = false;
      $("question").disabled = false; $("ask-btn").disabled = false; $("question").focus(); status("Ready.");
    } catch (e) { status(e.message); } finally { $("ingest-btn").disabled = false; }
  });

  $("ask-form").addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const q = $("question").value.trim(); if (!q || !cid) return;
    const mods = [...document.querySelectorAll("#filters input:checked")].map((i) => i.value);
    $("question").value = ""; $("ask-btn").disabled = true; status("Searching…");
    try {
      const r = await call("/api/ask", { collection_id: cid, question: q, modalities: mods });
      await show("You: " + q + "  →  " + r.mode, r.answer, r.citations); status("");
    } catch (e) { status(e.message); } finally { $("ask-btn").disabled = false; }
  });

  call("/health").then((h) => { $("mode").textContent = h.mode === "model" ? "model connected" : "offline mode"; })
    .catch(() => { $("mode").textContent = "server unreachable"; });
})();

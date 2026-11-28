"use strict";

// All repository-derived text is inserted with textContent / text nodes, never as HTML:
// commit messages, file names and author names are untrusted input.

const $ = (id) => document.getElementById(id);
const state = { repo: null, info: null, history: [], busy: false, health: null };

function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (v === undefined || v === null || v === false) continue;
    if (k === "class") node.className = v;
    else if (k === "text") node.textContent = v;
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else node.setAttribute(k, v === true ? "" : String(v));
  }
  for (const c of children.flat()) {
    if (c === null || c === undefined || c === false) continue;
    node.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return node;
}

function safeUrl(url) {
  try {
    const u = new URL(url);
    return u.protocol === "https:" && u.hostname === "github.com" ? u.href : null;
  } catch { return null; }
}

function link(url, text, cls) {
  const href = safeUrl(url);
  return href ? el("a", { href, target: "_blank", rel: "noopener noreferrer", class: cls, text })
              : el("span", { class: cls, text });
}

const fmtDate = (iso) => (iso || "").replace("T", " ");
const store = {
  get(k) { try { return localStorage.getItem(k); } catch { return null; } },
  set(k, v) { try { localStorage.setItem(k, v); } catch { /* storage unavailable */ } },
};

// ------------------------------------------------------------------ API
async function api(path, body) {
  const opts = body === undefined ? {} : {
    method: "POST",
    headers: { "Content-Type": "application/json", "X-Gitrag": "1" },
    body: JSON.stringify(body),
  };
  const res = await fetch(path, opts);
  let data = {};
  try { data = await res.json(); } catch { /* non-JSON */ }
  if (!res.ok) throw new Error(data.error || `Request failed (${res.status})`);
  return data;
}

async function pollJob(id, onUpdate) {
  for (;;) {
    const job = await api(`/api/jobs/${id}`);
    onUpdate(job);
    if (job.status !== "running") return job;
    await new Promise((r) => setTimeout(r, 700));
  }
}

// ------------------------------------------------------------------ repositories
async function refreshRecent() {
  try {
    const { repos } = await api("/api/repos");
    const list = $("recent");
    list.replaceChildren(...repos.map((r) => el("li", {},
      el("button", { type: "button", onclick: () => loadRepo(r.slug, false) },
        el("span", { text: r.slug }), el("span", { class: "n", text: `${r.commits.toLocaleString()} commits` })))));
    $("recent-card").hidden = repos.length === 0;
  } catch { /* server not reachable */ }
}

async function loadRepo(url, update) {
  if (state.busy) return;
  url = (url || "").trim();
  if (!url) return;
  setBusy(true);
  $("load-error").hidden = true;
  $("load-status").hidden = false;
  $("load-log").replaceChildren(el("li", { text: update ? "Fetching new commits…" : "Starting…" }));
  try {
    const { job } = await api("/api/index", { url, update, all_branches: $("all-branches").checked });
    const done = await pollJob(job, (j) => {
      if (j.log.length) $("load-log").replaceChildren(...j.log.slice(-8).map((l) => el("li", { text: l })));
      $("load-log").scrollTop = 1e9;
    });
    if (done.status === "error") throw new Error(done.error);
    setRepo(done.result);
    refreshRecent();
  } catch (e) {
    $("load-error").textContent = e.message;
    $("load-error").hidden = false;
  } finally {
    $("load-status").hidden = true;
    setBusy(false);
  }
}

function setRepo(info) {
  const switching = state.repo !== info.slug;
  state.repo = info.slug;
  state.info = info;
  $("repo-url").value = info.url;
  store.set("gitrag:lastRepo", info.slug);
  renderRepoCard(info);
  $("chat-title").textContent = info.slug;
  $("chat-sub").textContent = `${info.commits.toLocaleString()} commits indexed · ${info.scope}`;
  $("question").disabled = false;
  $("question").placeholder = `Ask about the history of ${info.slug}…`;
  $("ask-btn").disabled = false;
  $("new-chat").hidden = false;
  if (switching) newChat();
  $("question").focus();
}

function renderRepoCard(info) {
  const card = $("repo-card");
  const first = info.first_commit, last = info.last_commit;
  card.replaceChildren(
    el("span", { class: "label", text: "Loaded repository" }),
    el("h3", {}, link(info.url, info.slug)),
    el("div", { class: "stats" },
      el("div", { class: "stat" }, el("b", { text: info.commits.toLocaleString() }), el("span", { text: "commits" })),
      el("div", { class: "stat" }, el("b", { text: info.tags.toLocaleString() }), el("span", { text: "tags" }))),
    el("dl", {},
      first && el("dt", { text: "First commit" }),
      first && el("dd", {}, link(`${info.url}/commit/${first.sha}`, first.sha.slice(0, 10), "mono"), ` · ${fmtDate(first.author_date)}`),
      last && el("dt", { text: "Latest indexed commit" }),
      last && el("dd", {}, link(`${info.url}/commit/${last.sha}`, last.sha.slice(0, 10), "mono"), ` · ${fmtDate(last.author_date)}`),
      el("dt", { text: "Indexed" }), el("dd", { text: `${fmtDate(info.indexed_at)} · ${info.scope}` })),
    el("div", { class: "actions" },
      el("button", { type: "button", onclick: () => loadRepo(info.slug, true), text: "Fetch new commits" })));
  card.hidden = false;
}

// ------------------------------------------------------------------ chat
function newChat() {
  state.history = [];
  const thread = $("thread");
  thread.replaceChildren();
  renderSuggestions();
}

function renderSuggestions() {
  const box = $("suggestions");
  if (!state.info) { box.hidden = true; return; }
  const qs = ["What was the very first commit?", "What are the most recent changes?", "How many commits are in the history?"];
  if (state.info.recent_tags && state.info.recent_tags.length) qs.splice(2, 0, `What went into release ${state.info.recent_tags[0]}?`);
  box.replaceChildren(...qs.map((q) => el("button", { type: "button", text: q, onclick: () => ask(q) })));
  box.hidden = false;
}

function setBusy(b) {
  state.busy = b;
  $("load-btn").disabled = b;
  $("ask-btn").disabled = b || !state.repo;
  for (const btn of document.querySelectorAll("#suggestions button, #recent button, #repo-card button")) btn.disabled = b;
}

async function ask(question) {
  question = (question || "").trim();
  if (!question || !state.repo || state.busy) return;
  $("suggestions").hidden = true;
  const thread = $("thread");
  const userMsg = el("div", { class: "msg user" }, el("div", { class: "bubble-user", text: question }));
  thread.append(userMsg);
  const stage = el("span", { text: "Starting…" });
  const timer = el("span", { class: "timer", text: "0s" });
  const bubble = el("div", { class: "bubble" }, el("div", { class: "pending" }, el("span", { class: "spinner" }), stage, timer));
  thread.append(el("div", { class: "msg" }, bubble));
  thread.scrollTop = thread.scrollHeight;
  const t0 = Date.now();
  const tick = setInterval(() => { timer.textContent = `${Math.round((Date.now() - t0) / 1000)}s`; }, 1000);
  setBusy(true);
  try {
    const { job } = await api("/api/ask", {
      repo: state.repo, question, history: state.history.slice(-3),
      use_llm: $("use-llm").checked, judge: $("judge").checked, provider: $("provider").value,
    });
    const done = await pollJob(job, (j) => { if (j.log.length) stage.textContent = j.log[j.log.length - 1]; });
    if (done.status === "error") throw new Error(done.error);
    bubble.replaceChildren(...renderAnswer(done.result, done.elapsed));
    state.history.push({ question: done.result.interpreted_as || question, answer: done.result.answer_text });
  } catch (e) {
    bubble.replaceChildren(el("div", { class: "meta-row" }, el("span", { class: "badge err", text: "Error" })),
      el("div", { text: e.message }));
  } finally {
    clearInterval(tick);
    setBusy(false);
    $("question").focus({ preventScroll: true });
    userMsg.scrollIntoView({ block: "start" });   // read the new answer from its beginning
  }
}

function badgeFor(r) {
  if (r.mode === "extractive") return ["none", "Retrieval only · no AI"];
  return { answered: ["ok", "Verified answer"], partial: ["warn", "Partially answered"],
           not_found: ["none", "Not found in the history"] }[r.status] || ["none", r.status];
}

function renderAnswer(r, elapsed) {
  const out = [];
  const [cls, label] = badgeFor(r);
  out.push(el("div", { class: "meta-row" }, el("span", { class: `badge ${cls}`, text: label }),
    el("span", { class: "muted", text: r.answered_by ? `${elapsed}s · written by ${r.answered_by}, checked against the repository` : `${elapsed}s` })));
  if (r.interpreted_as) out.push(el("div", { class: "interpreted", text: `Interpreted as: “${r.interpreted_as}”` }));

  const urlFor = (sha) => (r.sources.find((s) => s.sha === sha) || {}).url || `https://github.com/${r.repository}/commit/${sha}`;

  if (r.mode === "extractive") {
    const items = r.retrieved_commits || [];
    if (!items.length) out.push(el("p", { text: "No commits in the history match this question." }));
    else {
      out.push(el("p", { class: "muted", text: "Matching commits, copied from the repository (nothing generated):" }));
      out.push(el("ul", { class: "retrieved" }, items.map((c) => el("li", { class: "source" },
        el("div", { class: "top" }, link(c.url, c.sha.slice(0, 10), "sha"), el("span", { text: fmtDate(c.author_date) }),
          el("span", { text: c.author })),
        el("div", { class: "subject", text: c.subject }),
        c.message_excerpt && el("div", { class: "excerpt", text: c.message_excerpt })))));
    }
  } else if (!r.claims.length) {
    out.push(el("p", { text: "The commit history does not contain enough information to answer this question." }));
  } else {
    out.push(el("ul", { class: "claims" }, r.claims.map((c) => {
      const shas = [...new Set(c.citations.map((x) => x.sha || "facts"))];
      return el("li", {}, c.text, shas.map((s) => s === "facts"
        ? el("span", { class: "chip", text: "repo facts", title: "Computed from the index" })
        : link(urlFor(s), s.slice(0, 10), "chip")));
    })));
  }

  if (r.gaps && r.gaps.length) {
    out.push(el("h4", { text: "Not documented in the history" }), el("ul", { class: "gaps" }, r.gaps.map((g) => el("li", { text: g }))));
  }
  if (r.sources && r.sources.length) {
    out.push(el("h4", { text: "Sources" }), el("div", { class: "sources" }, r.sources.map((s) => el("div", { class: "source" },
      el("div", { class: "top" }, link(s.url, s.sha.slice(0, 10), "sha"), el("span", { text: fmtDate(s.author_date) }),
        el("span", { text: s.author }),
        s.committer_date !== s.author_date && el("span", { class: "muted", text: `committed ${fmtDate(s.committer_date)}` })),
      el("div", { class: "subject", text: s.subject }),
      s.cited_paths.length > 0 && el("div", { class: "files", text: s.cited_paths.join(", ") })))));
  }
  if (r.claims && r.claims.length) {
    const quotes = r.claims.flatMap((c, i) => c.citations.map((x) => el("div", { class: "quote" },
      el("div", { class: "src", text: `#${i + 1} · ${x.source}${x.path ? " " + x.path : ""}${x.sha ? " · " + x.sha.slice(0, 10) : ""}` }),
      el("pre", { text: x.quote }))));
    out.push(el("details", {}, el("summary", { text: `Evidence behind each statement (${quotes.length} verified quote${quotes.length === 1 ? "" : "s"})` }), quotes));
  }
  const removed = r.removed_unverifiable || [];
  if (removed.length) {
    out.push(el("details", {}, el("summary", { text: `${removed.length} statement${removed.length === 1 ? "" : "s"} removed as unverifiable` }),
      el("ul", { class: "removed" }, removed.map((d) => el("li", {}, el("div", { text: d.text }),
        el("div", { class: "why", text: d.reasons.join("; ") }))))));
  }
  if (r.notes && r.notes.length) {
    out.push(el("details", {}, el("summary", { text: "Retrieval notes" }), el("ul", { class: "gaps" }, r.notes.map((n) => el("li", { text: n })))));
  }
  return out;
}

// ------------------------------------------------------------------ wiring
function autosize() {
  const t = $("question");
  t.style.height = "auto";
  t.style.height = `${Math.min(t.scrollHeight, 180)}px`;
}

$("load-form").addEventListener("submit", (e) => { e.preventDefault(); loadRepo($("repo-url").value, false); });
$("ask-form").addEventListener("submit", (e) => {
  e.preventDefault();
  const q = $("question").value;
  if (!q.trim() || state.busy) return;
  $("question").value = "";
  autosize();
  ask(q);
});
$("question").addEventListener("input", autosize);
$("question").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); $("ask-form").requestSubmit(); }
});
$("new-chat").addEventListener("click", newChat);
function updateModelControls() {
  const on = $("use-llm").checked;
  $("judge").disabled = !on;
  $("provider").disabled = !on;
  const h = state.health, p = $("provider").value, hint = $("key-hint");
  if (!h || !on) { hint.hidden = true; return; }
  const envVar = p === "openai" ? "OPENAI_API_KEY" : "ANTHROPIC_API_KEY";
  hint.hidden = false;
  hint.className = h.providers[p] ? "hint" : "hint warn-text";
  hint.textContent = h.providers[p]
    ? `Using ${h.models[p]}. API key found.`
    : p === "anthropic"
      ? `Using ${h.models[p]}. No ${envVar} is set where the server runs; unless you signed in with \`ant auth login\`, set it and restart \`gitrag serve\`.`
      : `Using ${h.models[p]}. No ${envVar} is set where the server runs, so answers will fail until you set it and restart \`gitrag serve\`.`;
}

async function loadHealth() {
  try {
    state.health = await api("/api/health");
    for (const opt of $("provider").options) {
      const model = state.health.models[opt.value];
      opt.textContent = `${opt.value === "openai" ? "OpenAI" : "Claude (Anthropic)"} · ${model}`;
    }
    const saved = store.get("gitrag:provider");
    $("provider").value = saved && saved in state.health.models ? saved : state.health.default_provider;
  } catch { /* older server */ }
  updateModelControls();
}

$("use-llm").addEventListener("change", updateModelControls);
$("provider").addEventListener("change", () => { store.set("gitrag:provider", $("provider").value); updateModelControls(); });
loadHealth();

refreshRecent();
const last = store.get("gitrag:lastRepo");
if (last) {
  api(`/api/info?repo=${encodeURIComponent(last)}`).then(setRepo).catch(() => {});
}

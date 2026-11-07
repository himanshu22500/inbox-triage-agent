/* Inbox Triage review UI: vanilla JS, no build step, no external requests.
 *
 * Safety rule for this file: email and model text only ever reaches the page
 * as text (text nodes / textContent via the h() helper), never as HTML.
 */
"use strict";

(() => {
  // ------------------------------------------------------------------ config

  const KEY_STORAGE = "inbox-triage.api-key";
  const STATUS_LABELS = {
    new: "New",
    queued: "Ready",
    escalated: "Escalated",
    spam: "Spam",
    error: "Error",
    approved: "Approved",
    edited: "Edited",
    rejected: "Rejected",
  };
  const FILTERS = {
    all: () => true,
    new: (s) => s.status === "new",
    review: (s) => s.status === "queued" || s.status === "escalated",
    done: (s) => ["approved", "edited", "rejected", "spam"].includes(s.status),
  };
  const FILTER_KEYS = ["all", "new", "review", "done"];
  const EMPTY_FILTER_TEXT = {
    all: ["No emails yet", "Ingest .eml or mbox files (or connect a mailbox) with the CLI, then refresh."],
    new: ["Nothing new", "Every email has been triaged."],
    review: ["All caught up", "No drafts are waiting for review."],
    done: ["Nothing done yet", "Approved, edited, rejected and spam emails show up here."],
  };
  const REVIEWED = new Set(["approved", "edited", "rejected"]);
  const ACTIONABLE = new Set(["queued", "escalated"]);
  const RETRIAGEABLE = new Set(["queued", "escalated", "spam", "error"]);
  const ACTION_DONE = { approve: "approved", edit: "edited", reject: "rejected" };
  const CITE_RE = /\[([^[\]\s]{1,160})\]/g;
  const ACTIVE_JOB = new Set(["pending", "running", "failed"]);

  const state = {
    emails: [],
    emailsSig: "",
    filter: "all",
    selectedId: null,
    detail: null, // {email, thread, triage, reviews}
    audit: null, // [AuditEntry] or null
    bodyView: "clean",
    draftOriginal: "",
    busy: false, // a review action is in flight
    triageRun: null, // {stop} while "Triage new emails" runs
    triaging: new Map(), // email id -> progress label while a single triage runs
    loadToken: 0,
    stats: null,
    activeCite: null,
    citeReturnFocus: null,
  };

  let apiKey = readKey();
  let keyPrompt = null;
  let keyDeclined = false; // after a cancel, only an explicit "Enter API key" asks again

  // ----------------------------------------------------------------- helpers

  const $ = (id) => document.getElementById(id);
  const enc = encodeURIComponent;
  const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
  const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;
  const PROPS = new Set(["value", "disabled", "hidden", "readOnly", "checked", "tabIndex", "open"]);

  /** Build an element. String children become text nodes: never parsed as HTML. */
  function h(tag, props, ...children) {
    const node = document.createElement(tag);
    for (const [key, value] of Object.entries(props || {})) {
      if (value == null || value === false) continue;
      if (key === "class") node.className = value;
      else if (key === "dataset") Object.assign(node.dataset, value);
      else if (key.startsWith("on") && typeof value === "function") {
        node.addEventListener(key.slice(2), value);
      } else if (PROPS.has(key)) node[key] = value;
      else node.setAttribute(key, value === true ? "" : String(value));
    }
    return put(node, ...children);
  }

  /** Append children: arrays are flattened, null/false skipped, strings become text. */
  function put(node, ...children) {
    for (const child of children.flat(Infinity)) {
      if (child == null || child === false) continue;
      node.append(child instanceof Node ? child : String(child));
    }
    return node;
  }

  /** Replace a node's children (same rules as put). */
  function fill(node, ...children) {
    node.replaceChildren();
    return put(node, ...children);
  }

  function readKey() {
    try {
      return localStorage.getItem(KEY_STORAGE) || "";
    } catch {
      return "";
    }
  }

  function writeKey(key) {
    apiKey = key;
    try {
      if (key) localStorage.setItem(KEY_STORAGE, key);
      else localStorage.removeItem(KEY_STORAGE);
    } catch {
      /* private mode: the key lives in memory for this tab */
    }
  }

  function label(value) {
    if (!value) return "";
    const text = String(value).replace(/_/g, " ");
    return text.charAt(0).toUpperCase() + text.slice(1);
  }

  function displayName(sender) {
    if (!sender) return "";
    const match = /^\s*"?([^"<]*?)"?\s*<([^>]*)>\s*$/.exec(sender);
    if (match) return match[1].trim() || match[2].trim();
    return sender.trim();
  }

  function parseDate(iso) {
    if (!iso) return null;
    const d = new Date(iso);
    return Number.isNaN(d.getTime()) ? null : d;
  }

  function fmtShort(iso) {
    const d = parseDate(iso);
    if (!d) return "";
    const now = new Date();
    if (d.toDateString() === now.toDateString()) {
      return d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
    }
    if (d.getFullYear() === now.getFullYear()) {
      return d.toLocaleDateString([], { month: "short", day: "numeric" });
    }
    return d.toLocaleDateString([], { year: "numeric", month: "short", day: "numeric" });
  }

  function fmtLong(iso) {
    const d = parseDate(iso);
    return d ? d.toLocaleString([], { dateStyle: "medium", timeStyle: "short" }) : "Unknown date";
  }

  function fmtMs(ms) {
    if (ms == null || Number.isNaN(ms)) return "–";
    if (ms < 1000) return `${Math.round(ms)} ms`;
    if (ms < 60000) return `${(ms / 1000).toFixed(1)} s`;
    return `${Math.floor(ms / 60000)} m ${Math.round((ms % 60000) / 1000)} s`;
  }

  const fmtNum = (n) => (n == null ? "–" : Number(n).toLocaleString());

  function badge(status) {
    const known = status in STATUS_LABELS ? status : "other";
    return h("span", { class: `badge s-${known}` }, STATUS_LABELS[status] || label(status));
  }

  function priorityDot(priority) {
    const known = ["urgent", "high", "normal", "low"].includes(priority) ? priority : "none";
    const title = priority ? `${label(priority)} priority` : "Not triaged";
    return h("span", { class: `pdot p-${known}`, title, "aria-label": title, role: "img" });
  }

  function routeChip(route) {
    const known = /^[a-z_]+$/.test(route) ? route : "other";
    return h("span", { class: `chip route-${known}`, title: "Route" }, label(route));
  }

  function emptyState(title, text, ...extra) {
    return h("div", { class: "empty" }, h("strong", null, title), text ? h("p", null, text) : null, extra);
  }

  function loadingState(text) {
    return h("div", { class: "loading", role: "status" }, h("span", { class: "spinner", "aria-hidden": "true" }), text);
  }

  // ----------------------------------------------------------------- toasts

  function toast(message, kind = "info", ms = 4500) {
    const node = h("div", { class: `toast ${kind}`, role: kind === "error" ? "alert" : "status" }, message);
    $("toasts").append(node);
    setTimeout(() => node.remove(), kind === "error" ? ms + 2500 : ms);
  }

  function toastError(err) {
    toast(err && err.message ? err.message : "Something went wrong.", "error");
  }

  // -------------------------------------------------------------------- API

  class ApiError extends Error {
    constructor(status, message, retryAfter) {
      super(message);
      this.status = status;
      this.retryAfter = retryAfter;
    }
  }

  function errorMessage(status, data, retryAfter) {
    let detail = "";
    if (data && typeof data.detail === "string") detail = data.detail;
    else if (data && Array.isArray(data.detail) && data.detail.length) {
      detail = data.detail.map((e) => e.msg).filter(Boolean).join("; ");
    }
    if (!detail) detail = `Request failed (HTTP ${status}).`;
    if (status === 429 && retryAfter) detail += ` Retry in ${retryAfter} s.`;
    return detail;
  }

  /** fetch + JSON; returns {status, data}. On 401 asks for the API key once and retries. */
  async function request(path, { method = "GET", body } = {}) {
    for (;;) {
      const headers = { Accept: "application/json" };
      if (body !== undefined) headers["Content-Type"] = "application/json";
      if (apiKey) headers["X-API-Key"] = apiKey;
      let res;
      try {
        res = await fetch(path, {
          method,
          headers,
          body: body === undefined ? undefined : JSON.stringify(body),
        });
      } catch {
        throw new ApiError(0, "Can't reach the server.");
      }
      if (res.status === 401) {
        if (!keyDeclined && (await askForKey(Boolean(apiKey)))) continue;
        throw new ApiError(401, "An API key is required.");
      }
      const text = await res.text();
      let data = null;
      if (text) {
        try {
          data = JSON.parse(text);
        } catch {
          data = null;
        }
      }
      if (!res.ok) {
        const retryAfter = res.headers.get("Retry-After");
        throw new ApiError(res.status, errorMessage(res.status, data, retryAfter), retryAfter);
      }
      return { status: res.status, data };
    }
  }

  const api = async (path, opts) => (await request(path, opts)).data;

  /** One shared prompt, however many requests hit a 401 at once. */
  function askForKey(rejected) {
    if (keyPrompt) return keyPrompt;
    keyPrompt = new Promise((resolve) => {
      const dialog = $("key-dialog");
      const input = $("key-input");
      $("key-error").hidden = !rejected;
      input.value = "";
      const finish = (ok) => {
        dialog.removeEventListener("close", onClose);
        keyPrompt = null;
        resolve(ok);
      };
      const onClose = () => {
        const key = input.value.trim();
        input.value = "";
        if (dialog.returnValue === "ok" && key) {
          writeKey(key);
          keyDeclined = false;
          finish(true);
        } else {
          keyDeclined = true;
          finish(false);
        }
      };
      dialog.addEventListener("close", onClose);
      dialog.returnValue = "";
      if (!dialog.open) dialog.showModal();
      input.focus();
    });
    return keyPrompt;
  }

  // ------------------------------------------------------------ inbox list

  function filtered() {
    return state.emails.filter(FILTERS[state.filter]);
  }

  function renderTabs() {
    for (const tab of document.querySelectorAll(".tab")) {
      const key = tab.dataset.filter;
      const selected = key === state.filter;
      tab.setAttribute("aria-selected", String(selected));
      tab.tabIndex = selected ? 0 : -1;
      const n = state.emails.filter(FILTERS[key]).length;
      tab.querySelector(".tab-count").textContent = n ? String(n) : "";
    }
  }

  function emailItem(s) {
    const button = h(
      "button",
      {
        type: "button",
        class: `email-item${s.status === "new" ? " is-new" : ""}`,
        "aria-current": String(s.id === state.selectedId),
        dataset: { id: s.id },
        onclick: () => selectEmail(s.id),
      },
      priorityDot(s.priority),
      h("span", { class: "from" }, displayName(s.sender) || "(unknown sender)"),
      h("time", { class: "time", datetime: s.date || null }, fmtShort(s.date)),
      h("span", { class: "subject" }, s.subject || "(no subject)"),
      h(
        "span",
        { class: "meta" },
        badge(s.status),
        s.route ? routeChip(s.route) : null,
        s.category && s.category !== s.route
          ? h("span", { class: "chip", title: "Category" }, label(s.category))
          : null,
      ),
    );
    return h("li", null, button);
  }

  function renderList() {
    renderTabs();
    const list = $("email-list");
    const focusedId = document.activeElement?.closest?.(".email-item")?.dataset.id;
    const items = filtered();
    if (!items.length) {
      const [title, text] = EMPTY_FILTER_TEXT[state.filter];
      list.replaceChildren(h("li", null, emptyState(title, text)));
      return;
    }
    list.replaceChildren(...items.map(emailItem));
    if (focusedId) listButton(focusedId)?.focus();
  }

  function listButton(id) {
    for (const node of document.querySelectorAll(".email-item")) {
      if (node.dataset.id === id) return node;
    }
    return null;
  }

  function markSelected() {
    for (const node of document.querySelectorAll(".email-item")) {
      node.setAttribute("aria-current", String(node.dataset.id === state.selectedId));
    }
    listButton(state.selectedId)?.scrollIntoView({ block: "nearest" });
  }

  function renderListLoading() {
    const rows = Array.from({ length: 6 }, () =>
      h("li", { class: "skeleton", "aria-hidden": "true" }, h("span", { style: "width:55%" }), h("span", { style: "width:85%" })),
    );
    $("email-list").replaceChildren(...rows);
  }

  async function loadEmails({ quiet = false } = {}) {
    if (!quiet && !state.emails.length) renderListLoading();
    try {
      const emails = await api("/api/emails?limit=10000");
      const sig = JSON.stringify(emails);
      if (sig === state.emailsSig) return;
      state.emails = emails;
      state.emailsSig = sig;
      renderList();
      syncSelectedDetail();
    } catch (err) {
      if (quiet) return;
      if (err.status === 401) {
        $("email-list").replaceChildren(
          h("li", null, emptyState("Locked", "This server needs an API key.",
            h("button", { type: "button", class: "btn primary", onclick: unlock }, "Enter API key"))),
        );
      } else {
        $("email-list").replaceChildren(
          h("li", null, emptyState("Couldn't load the inbox", err.message,
            h("button", { type: "button", class: "btn", onclick: () => loadEmails() }, "Try again"))),
        );
      }
    }
  }

  async function unlock() {
    keyDeclined = false;
    if (await askForKey(false)) refreshAll();
  }

  /** When polling shows the selected email's status changed, reload its detail. */
  function syncSelectedDetail() {
    if (!state.selectedId || !state.detail || state.detail.email.id !== state.selectedId) return;
    const summary = state.emails.find((s) => s.id === state.selectedId);
    const shown = state.detail.triage ? state.detail.triage.status : "new";
    if (summary && summary.status !== shown && !draftDirty() && !state.busy) {
      loadDetail(state.selectedId, { quiet: true });
    }
  }

  function setFilter(key) {
    if (!FILTERS[key] || key === state.filter) return;
    state.filter = key;
    renderList();
    markSelected();
  }

  function move(delta) {
    const items = filtered();
    if (!items.length) return;
    const idx = items.findIndex((s) => s.id === state.selectedId);
    const next = idx < 0 ? items[delta > 0 ? 0 : items.length - 1] : items[idx + delta];
    if (!next) return;
    selectEmail(next.id).then(() => {
      if (document.activeElement?.closest?.(".inbox")) listButton(next.id)?.focus();
    });
  }

  // ---------------------------------------------------------------- stats

  async function loadStats() {
    try {
      state.stats = await api("/api/stats");
    } catch {
      return;
    }
    renderStats();
  }

  function renderStats() {
    const s = state.stats;
    if (!s) return;
    const byStatus = s.by_status || {};
    const toReview = (byStatus.queued || 0) + (byStatus.escalated || 0);
    const items = [
      ["Emails", fmtNum(s.emails)],
      ["To review", fmtNum(toReview)],
      ["Avg latency", s.latency_ms_mean == null ? "–" : fmtMs(s.latency_ms_mean)],
      ["LLM calls / email", s.llm_calls_mean == null ? "–" : s.llm_calls_mean.toFixed(1)],
      ["Tokens / email", s.tokens_mean == null ? "–" : fmtNum(Math.round(s.tokens_mean))],
    ];
    if (s.jobs) {
      items.push(["In queue", fmtNum((s.jobs.pending || 0) + (s.jobs.running || 0))]);
    }
    $("stats").replaceChildren(
      ...items.map(([k, v]) => h("div", { class: "stat" }, h("dt", null, k), h("dd", null, v))),
    );
    const dead = s.jobs ? s.jobs.dead || 0 : 0;
    $("dead-btn").hidden = !dead;
    $("dead-count").textContent = dead ? `(${dead})` : "";
    const caps = s.capabilities || {};
    const canTriage = caps.pipeline || caps.queue;
    const button = $("triage-new");
    if (!state.triageRun) {
      button.disabled = canTriage === false;
      button.title = canTriage === false ? "No triage pipeline or job queue is configured" : "";
    }
  }

  // ---------------------------------------------------------------- detail

  function setHash(id) {
    try {
      history.replaceState(null, "", id ? `#${enc(id)}` : location.pathname + location.search);
    } catch {
      /* file:// or sandboxed: ignore */
    }
  }

  async function selectEmail(id) {
    if (id !== state.selectedId && draftDirty() && !confirm("Discard your unsaved edit?")) return;
    state.selectedId = id;
    state.detail = null;
    state.audit = null;
    state.bodyView = "clean";
    closeSource(false);
    setHash(id);
    document.body.classList.add("detail-open");
    markSelected();
    await loadDetail(id);
  }

  async function loadDetail(id, { quiet = false } = {}) {
    const token = ++state.loadToken;
    if (!quiet) {
      $("message-pane").replaceChildren(loadingState("Loading email…"));
      $("review-pane").replaceChildren();
    }
    try {
      const [detail, audit] = await Promise.all([
        api(`/api/emails/${enc(id)}`),
        api(`/api/emails/${enc(id)}/audit`).catch(() => null),
      ]);
      if (token !== state.loadToken) return;
      state.detail = detail;
      state.audit = audit;
      renderDetail();
    } catch (err) {
      if (token !== state.loadToken) return;
      if (quiet) {
        toastError(err);
        return;
      }
      $("message-pane").replaceChildren(
        backButton(),
        emptyState(err.status === 404 ? "Email not found" : "Couldn't load this email", err.message),
      );
      $("review-pane").replaceChildren();
    }
  }

  function renderNothingSelected() {
    $("message-pane").replaceChildren(
      emptyState("Select an email", "Pick an email from the inbox to see its triage result and draft reply."),
    );
    $("review-pane").replaceChildren(
      emptyState("No draft open", "Drafts, their sources and the critic's report appear here."),
    );
  }

  function backButton() {
    return h("button", { type: "button", class: "btn ghost small back-btn", onclick: backToList }, "← Inbox");
  }

  function backToList() {
    document.body.classList.remove("detail-open");
    listButton(state.selectedId)?.focus();
  }

  function renderDetail() {
    renderMessage();
    renderReview();
  }

  // -- message pane

  function renderMessage() {
    const { email, thread, triage } = state.detail;
    const hasClean = Boolean(email.clean_body && email.clean_body.trim());
    if (!hasClean) state.bodyView = "raw";
    const nodes = [
      backButton(),
      h(
        "header",
        { class: "msg-head" },
        h("h2", null, email.subject || "(no subject)"),
        h(
          "dl",
          { class: "msg-meta" },
          h("dt", null, "From"),
          h("dd", null, email.sender || "Unknown"),
          email.to ? [h("dt", null, "To"), h("dd", null, email.to)] : null,
          h("dt", null, "Date"),
          h("dd", null, fmtLong(email.date)),
        ),
      ),
      h(
        "div",
        { class: "section-head" },
        h("h3", { id: "body-heading" }),
        h(
          "div",
          { class: "segmented", role: "group", "aria-label": "Message view" },
          h("button", { type: "button", id: "view-clean", disabled: !hasClean, onclick: () => setBodyView("clean") }, "Latest message"),
          h("button", { type: "button", id: "view-raw", onclick: () => setBodyView("raw") }, "Raw"),
        ),
      ),
      h("pre", { class: "mail-body", id: "mail-body", tabindex: "0", "aria-labelledby": "body-heading" }),
    ];
    if (thread.length) {
      const current = parseDate(email.date);
      nodes.push(
        h("div", { class: "section-head" }, h("h3", null, `Thread · ${plural(thread.length, "other message")}`)),
        h(
          "div",
          { class: "thread" },
          thread.map((m) => {
            const when = parseDate(m.date);
            const later = current && when && when > current;
            return h(
              "details",
              null,
              h(
                "summary",
                null,
                h("span", { class: "who" }, displayName(m.sender) || "(unknown sender)"),
                later ? h("span", { class: "later-tag" }, "later") : null,
                h("span", { class: "when" }, fmtShort(m.date)),
              ),
              h("pre", null, m.clean_body || m.body || "(empty)"),
            );
          }),
        ),
      );
    }
    nodes.push(triage ? triageCard(triage) : untriagedCard(email.id));
    if (triage) nodes.push(metricsCard(triage));
    $("message-pane").replaceChildren(...nodes);
    setBodyView(state.bodyView);
  }

  function setBodyView(view) {
    const email = state.detail?.email;
    if (!email) return;
    if (view === "clean" && !(email.clean_body && email.clean_body.trim())) view = "raw";
    state.bodyView = view;
    const pre = $("mail-body");
    if (!pre) return;
    pre.textContent = (view === "clean" ? email.clean_body : email.body) || "(empty)";
    pre.classList.toggle("raw", view === "raw");
    $("body-heading").textContent = view === "clean" ? "Latest message" : "Raw message";
    $("view-clean").setAttribute("aria-pressed", String(view === "clean"));
    $("view-raw").setAttribute("aria-pressed", String(view === "raw"));
  }

  function triageButton(id, text) {
    const progress = state.triaging.get(id);
    return h(
      "button",
      { type: "button", class: "btn small", disabled: Boolean(progress), onclick: () => triageOne(id) },
      progress ? [h("span", { class: "spinner", "aria-hidden": "true" }), progress] : text,
    );
  }

  function untriagedCard(id) {
    return h(
      "section",
      { class: "card", "aria-label": "Triage result" },
      h("div", { class: "card-head" }, h("h3", null, "Triage"), badge("new")),
      h("p", { class: "muted" }, "Not triaged yet. Triage classifies the email, routes it, and drafts a cited reply."),
      h("button", { type: "button", class: "btn primary", disabled: state.triaging.has(id), onclick: () => triageOne(id) },
        state.triaging.has(id) ? [h("span", { class: "spinner", "aria-hidden": "true" }), state.triaging.get(id)] : "Triage this email"),
    );
  }

  function field(name, ...value) {
    return h("div", { class: "field" }, h("dt", null, name), h("dd", null, ...value));
  }

  function triageCard(t) {
    const c = t.classification;
    const r = t.routing;
    const head = h(
      "div",
      { class: "card-head" },
      h("h3", null, "Triage"),
      h("span", null, badge(t.status), " ",
        RETRIAGEABLE.has(t.status) ? triageButton(t.email_id, "Re-triage") : null),
    );
    const parts = [head];
    if (t.status === "error") {
      parts.push(h("div", { class: "banner danger" }, h("strong", null, "Triage failed"), t.error || "No error detail."));
    }
    if (c) {
      const pct = Math.round((c.confidence ?? 0) * 100);
      const meter = h("span", { class: `meter${pct < 50 ? " low" : ""}`, "aria-hidden": "true" }, h("span"));
      meter.firstChild.style.width = `${Math.max(0, Math.min(100, pct))}%`;
      parts.push(
        h(
          "dl",
          { class: "fields" },
          field("Category", label(c.category)),
          field("Intent", label(c.intent)),
          field("Priority", priorityDot(c.priority), label(c.priority)),
          field("Sentiment", label(c.sentiment)),
          field("Route", r ? routeChip(r.route) : "–"),
          field("Confidence", meter, `${pct}%`),
          field("Flags", c.flags && c.flags.length ? c.flags.map((f) => h("span", { class: "chip flag" }, label(f))) : h("span", { class: "muted" }, "None")),
        ),
        c.summary ? h("p", { class: "summary-text" }, c.summary) : null,
      );
    } else if (t.status !== "error") {
      parts.push(h("p", { class: "muted" }, "No classification recorded."));
    }
    if (r && r.reasons && r.reasons.length) {
      parts.push(h("ul", { class: "reasons", "aria-label": "Routing reasons" }, r.reasons.map((x) => h("li", null, x))));
    }
    return h("section", { class: "card", "aria-label": "Triage result" }, parts);
  }

  function metricsCard(t) {
    const tokens = (t.input_tokens || 0) + (t.output_tokens || 0);
    const steps = t.steps || [];
    const max = Math.max(1, ...steps.map((s) => s.latency_ms || 0));
    const line = h(
      "div",
      { class: "metrics-line" },
      h("span", null, "Latency ", h("b", null, fmtMs(t.latency_ms))),
      h("span", null, "LLM calls ", h("b", null, fmtNum(t.llm_calls))),
      h("span", null, "Tokens ", h("b", null, fmtNum(tokens)), ` (${fmtNum(t.input_tokens)} in / ${fmtNum(t.output_tokens)} out)`),
      t.critic_rounds ? h("span", null, "Critic rounds ", h("b", null, String(t.critic_rounds))) : null,
    );
    const rows = steps.map((s) => {
      const bar = h("span", { class: "bar", "aria-hidden": "true" }, h("span"));
      bar.firstChild.style.width = `${((s.latency_ms || 0) / max) * 100}%`;
      const extra = s.llm_calls ? ` · ${plural(s.llm_calls, "call")}` : "";
      return [h("span", { class: "name" }, s.step), bar, h("span", { class: "val" }, fmtMs(s.latency_ms) + extra)];
    });
    return h(
      "section",
      { class: "card", "aria-label": "Metrics" },
      h("div", { class: "card-head" }, h("h3", null, "Metrics")),
      line,
      rows.length ? h("div", { class: "steps" }, rows) : null,
    );
  }

  // -- review pane

  function retrievedMap() {
    const map = new Map();
    for (const rc of state.detail?.triage?.retrieved || []) map.set(rc.chunk.chunk_id, rc);
    return map;
  }

  function lastReview() {
    const reviews = state.detail?.reviews || [];
    return reviews.length ? reviews[reviews.length - 1] : null;
  }

  function canAct() {
    const t = state.detail?.triage;
    return Boolean(t && ACTIONABLE.has(t.status) && !state.busy);
  }

  function draftDirty() {
    const editor = $("draft-editor");
    return Boolean(editor && !editor.readOnly && editor.value !== state.draftOriginal);
  }

  function renderReview() {
    const pane = $("review-pane");
    const { email, triage } = state.detail;
    if (!triage) {
      pane.replaceChildren(
        emptyState("No draft yet", "Triage this email to classify it and draft a reply with cited sources.",
          triageButton(email.id, "Triage this email")),
      );
      return;
    }
    const content = h("div", { class: "review-content" });
    const status = triage.status;
    const review = lastReview();

    if (status === "escalated") {
      const reasons = [...(triage.routing?.reasons || [])];
      if (triage.critic?.verdict === "escalate") {
        for (const issue of triage.critic.issues || []) reasons.push(`Critic: ${issue.detail}`);
      }
      content.append(
        h("div", { class: "banner warn", role: "status" },
          h("strong", null, "Escalated: a human needs to handle this"),
          triage.draft ? "The draft is on hold. Check it carefully, edit it, or reject it." : "No draft was written.",
          reasons.length ? h("ul", null, reasons.map((x) => h("li", null, x))) : null),
      );
    } else if (status === "spam") {
      content.append(h("div", { class: "banner neutral" }, h("strong", null, "Marked as spam"), "No reply was drafted."));
    } else if (status === "error") {
      content.append(h("div", { class: "banner danger" }, h("strong", null, "Triage failed"), "Re-triage the email to try again."));
    } else if (REVIEWED.has(status)) {
      const kind = status === "rejected" ? "danger" : "ok";
      const who = review ? [" by ", review.actor || "a reviewer", " · ", fmtShort(review.created_at)] : [];
      content.append(
        h("div", { class: `banner ${kind}` },
          h("strong", null, STATUS_LABELS[status], who),
          status === "rejected" && review?.reason ? `Reason: ${review.reason}` : null,
          status === "edited" ? "The edited reply below was saved and becomes an example for future drafts." : null,
          status === "approved" ? "The draft was approved as written." : null),
      );
    }

    const draft = triage.draft;
    const reviewed = REVIEWED.has(status);
    const editable = ACTIONABLE.has(status);
    if (draft || editable || (reviewed && review?.final_body)) {
      const text = reviewed ? (review?.final_body || draft?.body || "") : draft?.body || "";
      state.draftOriginal = text;
      const editor = h("textarea", {
        id: "draft-editor",
        class: "draft-editor",
        "aria-label": "Draft reply",
        spellcheck: "true",
        readOnly: !editable,
        placeholder: editable && !draft ? "No draft was written. Type a reply and save it as an edit." : null,
        oninput: onDraftInput,
      });
      editor.value = text;
      put(
        content,
        h("div", { class: "section-head" }, h("h3", null, reviewed ? "Final reply" : "Draft reply"),
          draft && draft.revision ? h("span", { class: "chip", title: "Critic revision rounds" }, `revision ${draft.revision}`) : null),
        draft?.subject ? h("p", { class: "draft-subject" }, `Subject: ${draft.subject}`) : null,
        editor,
        h("div", { class: "draft-status", id: "draft-status", "aria-live": "polite" }),
        h("div", { class: "citations", id: "citations", "aria-label": "Citations" }),
      );
      if (triage.retrieved && triage.retrieved.length) content.append(retrievedList(triage.retrieved));
    }
    if (triage.critic) content.append(criticCard(triage.critic, triage.critic_rounds));
    const history = historyCard();
    if (history) content.append(history);

    const nodes = [content];
    if (editable) nodes.push(actionBar(Boolean(draft && draft.body.trim())));
    pane.replaceChildren(...nodes);
    updateDraftState();
    renderCitations();
  }

  function actionBar(hasDraft) {
    return h(
      "div",
      { class: "action-bar", role: "toolbar", "aria-label": "Review actions" },
      h("button", { type: "button", class: "btn ok", id: "approve-btn", disabled: !hasDraft, title: "Approve the draft (a)", onclick: approve }, "Approve"),
      h("button", { type: "button", class: "btn", id: "edit-btn", disabled: true, title: "Save your edit (Ctrl/⌘ + Enter)", onclick: saveEdit }, "Save edit"),
      h("span", { class: "spacer" }),
      h("span", { class: "hint" }, h("kbd", null, "a"), " approve · ", h("kbd", null, "e"), " edit · ", h("kbd", null, "r"), " reject"),
      h("button", { type: "button", class: "btn danger-outline", id: "reject-btn", title: "Reject the draft (r)", onclick: openReject }, "Reject"),
    );
  }

  let citeTimer = 0;
  function onDraftInput() {
    updateDraftState();
    clearTimeout(citeTimer);
    citeTimer = setTimeout(renderCitations, 150);
  }

  function updateDraftState() {
    const editor = $("draft-editor");
    const status = $("draft-status");
    if (!editor || !status) return;
    const dirty = draftDirty();
    const editBtn = $("edit-btn");
    if (editBtn) editBtn.disabled = !dirty || !editor.value.trim() || state.busy;
    status.classList.toggle("changed", dirty);
    if (editor.readOnly) status.textContent = "";
    else if (dirty) status.textContent = "Edited, not saved. Ctrl/⌘ + Enter saves the edit.";
    else status.textContent = "Edit the text to enable Save edit.";
  }

  function citationIds() {
    const editor = $("draft-editor");
    const draft = state.detail?.triage?.draft;
    const known = retrievedMap();
    const cited = new Set((draft?.citations || []).map((c) => c.chunk_id));
    const ids = [];
    const seen = new Set();
    const text = editor ? editor.value : draft?.body || "";
    for (const match of text.matchAll(CITE_RE)) {
      const id = match[1];
      if (seen.has(id)) continue;
      if (known.has(id) || cited.has(id) || id.includes("#")) {
        seen.add(id);
        ids.push(id);
      }
    }
    if (!draftDirty()) {
      for (const id of cited) {
        if (!seen.has(id)) {
          seen.add(id);
          ids.push(id);
        }
      }
    }
    return ids;
  }

  function renderCitations() {
    const row = $("citations");
    if (!row) return;
    const known = retrievedMap();
    const ids = citationIds();
    if (!ids.length) {
      row.replaceChildren(h("span", { class: "muted" }, "No citations in this reply."));
      return;
    }
    row.replaceChildren(
      h("span", { class: "muted" }, "Sources:"),
      ...ids.map((id) => {
        const rc = known.get(id);
        return h(
          "button",
          {
            type: "button",
            class: `cite${rc ? "" : " missing"}`,
            "aria-pressed": String(state.activeCite === id),
            title: rc ? rc.chunk.title : "Not among the sources retrieved for this email",
            onclick: (e) => openSource(id, e.currentTarget),
          },
          id,
        );
      }),
    );
  }

  function retrievedList(retrieved) {
    return h(
      "details",
      { class: "retrieved" },
      h("summary", null, `All retrieved sources (${retrieved.length})`),
      h(
        "ol",
        null,
        retrieved.map((rc) =>
          h("li", null,
            h("button", { type: "button", class: "linklike", onclick: (e) => openSource(rc.chunk.chunk_id, e.currentTarget) }, rc.chunk.title || rc.chunk.chunk_id),
            " ",
            h("span", { class: "muted mono" }, `${rc.chunk.chunk_id} · ${Number(rc.score).toFixed(3)}`)),
        ),
      ),
    );
  }

  function criticCard(critic, rounds) {
    const check = (ok, name) => h("li", { class: `check ${ok ? "pass" : "fail"}` }, name);
    return h(
      "section",
      { class: "card", "aria-label": "Critic report" },
      h("div", { class: "card-head" },
        h("h3", null, "Critic"),
        h("span", { class: `badge v-${["approve", "revise", "escalate"].includes(critic.verdict) ? critic.verdict : "other"}` }, label(critic.verdict))),
      h("ul", { class: "checks" },
        check(critic.grounded, "Grounded"),
        check(!critic.pii_leak, "No PII leak"),
        check(critic.tone_ok, "Tone"),
        check(critic.policy_ok, "Policy")),
      critic.issues && critic.issues.length
        ? h("ul", { class: "issues" }, critic.issues.map((i) => h("li", null, h("span", { class: "issue-kind" }, i.kind), i.detail)))
        : h("p", { class: "muted", style: "margin:10px 0 0;font-size:13px" }, "No issues found."),
      rounds ? h("p", { class: "muted", style: "margin:8px 0 0;font-size:12px" }, `${plural(rounds, "revision round")} before this verdict.`) : null,
    );
  }

  function detailText(detail) {
    if (detail == null) return "";
    if (typeof detail !== "object") return String(detail);
    const text = Object.entries(detail)
      .filter(([, v]) => v != null && v !== "")
      .map(([k, v]) => `${label(k)}: ${typeof v === "object" ? JSON.stringify(v) : v}`)
      .join(" · ");
    return text.length > 300 ? `${text.slice(0, 300)}…` : text;
  }

  function historyCard() {
    let entries = [];
    if (Array.isArray(state.audit) && state.audit.length) {
      entries = [...state.audit]
        .sort((a, b) => String(b.ts).localeCompare(String(a.ts)) || (b.id || 0) - (a.id || 0))
        .map((e) => ({ action: e.action, actor: e.actor, ts: e.ts, detail: detailText(e.detail) }));
    } else if (state.detail.reviews.length) {
      entries = [...state.detail.reviews].reverse().map((r) => ({
        action: ACTION_DONE[r.action] || r.action,
        actor: r.actor || "",
        ts: r.created_at,
        detail: r.reason ? `Reason: ${r.reason}` : "",
      }));
    }
    if (!entries.length) return null;
    return h(
      "details",
      { class: "card audit" },
      h("summary", null, `History · ${plural(entries.length, "event")}`),
      h(
        "ol",
        { class: "timeline" },
        entries.map((e) =>
          h("li", null,
            h("div", { class: "t-head" },
              h("span", { class: "t-action" }, label(e.action)),
              e.actor ? h("span", { class: "t-actor" }, e.actor) : null,
              h("time", { class: "t-time", datetime: e.ts || null, title: fmtLong(e.ts) }, fmtShort(e.ts))),
            e.detail ? h("div", { class: "t-detail" }, e.detail) : null),
        ),
      ),
    );
  }

  // ---------------------------------------------------------- source panel

  function escapeRegExp(text) {
    return text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  }

  /** [start, end] of the quote in text: case- and whitespace-insensitive. */
  function findQuote(text, quote) {
    const q = String(quote || "").trim().replace(/^["'“”‘’]+|["'“”‘’]+$/g, "").trim();
    if (q.length < 3) return null;
    const pattern = q.split(/\s+/).map(escapeRegExp).join("\\s+");
    const match = new RegExp(pattern, "i").exec(text);
    return match ? [match.index, match.index + match[0].length] : null;
  }

  function highlighted(text, ranges) {
    const sorted = ranges.slice().sort((a, b) => a[0] - b[0]);
    const merged = [];
    for (const r of sorted) {
      const last = merged[merged.length - 1];
      if (last && r[0] <= last[1]) last[1] = Math.max(last[1], r[1]);
      else merged.push([r[0], r[1]]);
    }
    const out = [];
    let pos = 0;
    for (const [start, end] of merged) {
      if (start > pos) out.push(text.slice(pos, start));
      out.push(h("mark", null, text.slice(start, end)));
      pos = end;
    }
    if (pos < text.length) out.push(text.slice(pos));
    return out;
  }

  async function openSource(id, returnFocus) {
    state.activeCite = id;
    state.citeReturnFocus = returnFocus || null;
    for (const chip of document.querySelectorAll(".cite")) {
      chip.setAttribute("aria-pressed", String(chip.textContent === id));
    }
    const panel = $("source-panel");
    const body = $("source-body");
    panel.hidden = false;
    $("source-title").textContent = id;
    body.replaceChildren(loadingState("Loading source…"));
    $("source-close").focus();

    const rc = retrievedMap().get(id);
    let chunk = rc ? rc.chunk : null;
    if (!chunk) {
      try {
        chunk = await api(`/api/chunks/${enc(id)}`);
      } catch (err) {
        if (err.status !== 404) toastError(err);
      }
    }
    if (state.activeCite !== id) return;
    if (!chunk) {
      body.replaceChildren(
        h("div", { class: "banner danger" }, h("strong", null, "Unknown source"),
          `The reply cites [${id}], but no such source was retrieved for this email or exists in the knowledge base. Check that claim before sending.`),
      );
      return;
    }
    $("source-title").textContent = chunk.title || id;
    const quotes = (state.detail?.triage?.draft?.citations || []).filter((c) => c.chunk_id === id && c.quote);
    const ranges = [];
    const quoteNodes = quotes.map((c) => {
      const range = findQuote(chunk.text, c.quote);
      if (range) ranges.push(range);
      return h("blockquote", { class: `quote${range ? "" : " unmatched"}` }, c.quote,
        range ? null : h("small", null, "Not found word for word in the source."));
    });
    fill(
      body,
      h("div", { class: "source-meta" },
        h("span", { class: "chip mono" }, chunk.chunk_id),
        chunk.source ? h("span", { class: "chip" }, label(chunk.source)) : null,
        rc ? h("span", { class: "chip", title: "Fused retrieval score" }, `score ${Number(rc.score).toFixed(3)}`) : null,
        rc && rc.bm25_rank ? h("span", { class: "chip" }, `BM25 #${rc.bm25_rank}`) : null,
        rc && rc.dense_rank ? h("span", { class: "chip" }, `dense #${rc.dense_rank}`) : null,
        rc ? null : h("span", { class: "chip flag" }, "not retrieved for this email")),
      quoteNodes.length ? h("h3", { style: "margin-bottom:8px" }, quoteNodes.length > 1 ? "Quoted spans" : "Quoted span") : null,
      quoteNodes,
      h("h3", { style: "margin:4px 0 8px" }, "Source text"),
      h("pre", { class: "source-text" }, highlighted(chunk.text || "", ranges)),
    );
    body.querySelector("mark")?.scrollIntoView({ block: "center" });
  }

  function closeSource(restoreFocus = true) {
    const panel = $("source-panel");
    if (panel.hidden) return;
    panel.hidden = true;
    state.activeCite = null;
    for (const chip of document.querySelectorAll(".cite")) chip.setAttribute("aria-pressed", "false");
    if (restoreFocus && state.citeReturnFocus?.isConnected) state.citeReturnFocus.focus();
    state.citeReturnFocus = null;
  }

  // --------------------------------------------------------------- actions

  function neighbourOf(id) {
    const items = filtered();
    const idx = items.findIndex((s) => s.id === id);
    if (idx < 0) return null;
    return (items[idx + 1] || items[idx - 1] || null)?.id ?? null;
  }

  async function submitReview(action, extra = {}) {
    if (!canAct()) return;
    const id = state.detail.email.id;
    const neighbour = neighbourOf(id);
    state.busy = true;
    setActionsBusy(action);
    try {
      await api(`/api/emails/${enc(id)}/review`, { method: "POST", body: { action, ...extra } });
      const status = ACTION_DONE[action];
      const summary = state.emails.find((s) => s.id === id);
      if (summary) summary.status = status;
      state.emailsSig = "";
      state.draftOriginal = $("draft-editor")?.value ?? "";
      toast(`${STATUS_LABELS[status]}${action === "approve" ? "" : " and saved"}.`, "ok");
      renderList();
      state.busy = false;
      if (summary && !FILTERS[state.filter](summary) && neighbour) {
        await selectEmail(neighbour);
      } else {
        await loadDetail(id, { quiet: true });
        markSelected();
      }
      loadStats();
      loadEmails({ quiet: true });
    } catch (err) {
      toastError(err);
    } finally {
      state.busy = false;
      setActionsBusy(null);
    }
  }

  function setActionsBusy(action) {
    const buttons = { approve: $("approve-btn"), edit: $("edit-btn"), reject: $("reject-btn") };
    for (const [name, button] of Object.entries(buttons)) {
      if (!button) continue;
      if (action) {
        button.disabled = true;
        if (name === action) {
          button.dataset.label = button.textContent;
          button.replaceChildren(h("span", { class: "spinner", "aria-hidden": "true" }), "Saving…");
        }
      } else if (button.dataset.label) {
        button.textContent = button.dataset.label;
        delete button.dataset.label;
      }
    }
    if (!action) {
      const draft = state.detail?.triage?.draft;
      if (buttons.approve) buttons.approve.disabled = !(draft && draft.body.trim());
      if (buttons.reject) buttons.reject.disabled = false;
      updateDraftState();
    }
  }

  function approve() {
    if (!canAct()) return;
    const draft = state.detail.triage.draft;
    if (!draft || !draft.body.trim()) return toast("There is no draft to approve.", "error");
    if (draftDirty() && !confirm("You have unsaved edits. Approve the original draft instead?")) return;
    submitReview("approve");
  }

  function saveEdit() {
    if (!canAct() || !draftDirty()) return;
    const body = $("draft-editor").value;
    if (!body.trim()) return toast("The reply is empty.", "error");
    submitReview("edit", { body });
  }

  function openReject() {
    if (!canAct()) return;
    const dialog = $("reject-dialog");
    $("reject-reason").value = "";
    dialog.showModal();
    $("reject-reason").focus();
  }

  async function triageOne(id) {
    if (state.triaging.has(id)) return;
    state.triaging.set(id, "Triaging…");
    rerenderIfSelected(id);
    try {
      const { status, data } = await request(`/api/emails/${enc(id)}/triage`, { method: "POST" });
      if (status === 202) {
        state.triaging.set(id, "Queued…");
        rerenderIfSelected(id);
        await pollJob(data.id, id);
        toast("Triage finished.", "ok");
      } else {
        toast(`Triaged: ${STATUS_LABELS[data.status] || label(data.status)}.`, data.status === "error" ? "error" : "ok");
      }
    } catch (err) {
      toastError(err);
    } finally {
      state.triaging.delete(id);
      state.emailsSig = "";
      await Promise.all([loadEmails({ quiet: true }), loadStats()]);
      if (state.selectedId === id) await loadDetail(id, { quiet: true });
    }
  }

  function rerenderIfSelected(id) {
    if (state.selectedId === id && state.detail && state.detail.email.id === id) renderDetail();
  }

  /** Poll a queued job until it is done (or dead). */
  async function pollJob(jobId, emailId) {
    const deadline = Date.now() + 15 * 60 * 1000;
    let delay = 800;
    while (Date.now() < deadline) {
      await sleep(delay);
      delay = Math.min(delay * 1.5, 5000);
      let job;
      try {
        job = await api(`/api/jobs/${enc(jobId)}`);
      } catch (err) {
        if (err.status === 404) return null;
        throw err;
      }
      const progress = { pending: "Queued…", running: "Triaging…", failed: "Retrying…" }[job.status];
      if (progress && state.triaging.get(emailId) !== progress) {
        state.triaging.set(emailId, progress);
        rerenderIfSelected(emailId);
      }
      if (job.status === "done") return job;
      if (job.status === "dead") {
        const why = job.last_error ? `: ${job.last_error}` : ".";
        throw new ApiError(0, `Triage failed after ${plural(job.attempts, "attempt")}${why}`);
      }
    }
    throw new ApiError(0, "Still triaging. The inbox updates when it finishes.");
  }

  function setTriageButton(...content) {
    $("triage-new").replaceChildren(...content);
  }

  async function triageNew() {
    const button = $("triage-new");
    if (state.triageRun) {
      state.triageRun.stop = true;
      setTriageButton("Stopping…");
      button.disabled = true;
      return;
    }
    const run = (state.triageRun = { stop: false, done: 0 });
    const spinner = () => h("span", { class: "spinner", "aria-hidden": "true" });
    setTriageButton(spinner(), "Triaging…");
    try {
      const first = await request("/api/triage/pending?limit=1", { method: "POST" });
      if (first.status === 202) {
        const queued = first.data.queued || 0;
        if (!queued) return toast("No new emails to triage.");
        toast(`Queued ${plural(queued, "email")} for triage.`);
        await watchQueue(run, spinner);
        return;
      }
      run.done += first.data.triaged || 0;
      if (!run.done) return toast("No new emails to triage.");
      state.emailsSig = "";
      await loadEmails({ quiet: true });
      while (!run.stop) {
        const remaining = state.emails.filter(FILTERS.new).length;
        if (!remaining) break;
        setTriageButton(spinner(), `Triaging ${run.done + 1} of ${run.done + remaining} · Stop`);
        const next = await api("/api/triage/pending?limit=1", { method: "POST" });
        if (!next.triaged) break;
        run.done += next.triaged;
        await loadEmails({ quiet: true });
      }
      toast(`Triaged ${plural(run.done, "email")}.`, "ok");
    } catch (err) {
      toastError(err);
    } finally {
      state.triageRun = null;
      button.disabled = false;
      setTriageButton("Triage new emails");
      state.emailsSig = "";
      await Promise.all([loadEmails({ quiet: true }), loadStats()]);
    }
  }

  /** Queue mode: refresh the inbox while the worker drains the queue. */
  async function watchQueue(run, spinner) {
    const deadline = Date.now() + 30 * 60 * 1000;
    while (!run.stop && Date.now() < deadline) {
      await sleep(2500);
      await Promise.all([loadEmails({ quiet: true }), loadStats()]);
      const jobs = state.stats?.jobs || {};
      const active = [...ACTIVE_JOB].reduce((n, key) => n + (jobs[key] || 0), 0);
      if (!active) {
        toast("The triage queue is empty.", "ok");
        return;
      }
      setTriageButton(spinner(), `${active} in queue · Stop watching`);
    }
  }

  // ---------------------------------------------------------- dead letters

  async function openDeadLetters() {
    const dialog = $("dead-dialog");
    const list = $("dead-list");
    list.replaceChildren(loadingState("Loading…"));
    dialog.showModal();
    try {
      const jobs = await api("/api/dead-letters");
      if (!jobs.length) {
        list.replaceChildren(h("p", { class: "muted" }, "No failed jobs."));
        return;
      }
      list.replaceChildren(
        ...jobs.map((job) =>
          h("div", { class: "dead-item" },
            h("div", null,
              h("strong", null, `Job #${job.id}`), " · ",
              h("button", { type: "button", class: "linklike", onclick: () => { dialog.close(); selectEmail(job.email_id); } }, job.email_id),
              ` · ${job.attempts}/${job.max_attempts} attempts`),
            h("div", { class: "err" }, job.last_error || "No error recorded."),
            h("button", { type: "button", class: "btn small", onclick: (e) => requeue(job, e.currentTarget) }, "Requeue")),
        ),
      );
    } catch (err) {
      list.replaceChildren(h("p", { class: "field-error" }, err.message));
    }
  }

  async function requeue(job, button) {
    button.disabled = true;
    try {
      await api(`/api/dead-letters/${enc(job.id)}/requeue`, { method: "POST" });
      button.textContent = "Requeued";
      toast(`Job #${job.id} requeued.`, "ok");
      loadStats();
    } catch (err) {
      button.disabled = false;
      toastError(err);
    }
  }

  // -------------------------------------------------------------- keyboard

  function isTyping(target) {
    return target instanceof HTMLElement &&
      (target.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(target.tagName));
  }

  function onKeydown(e) {
    if (e.defaultPrevented || document.querySelector("dialog[open]")) return;
    const target = e.target;
    const typing = isTyping(target);
    if (e.key === "Escape") {
      if (!$("source-panel").hidden) {
        closeSource(true);
        e.preventDefault();
      } else if (typing) {
        target.blur();
      } else if (document.body.classList.contains("detail-open") && window.matchMedia("(max-width: 760px)").matches) {
        backToList();
      }
      return;
    }
    if (typing) {
      if (target.id === "draft-editor" && e.key === "Enter" && (e.metaKey || e.ctrlKey)) {
        e.preventDefault();
        saveEdit();
      }
      return;
    }
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    const inList = target === document.body || Boolean(target.closest?.(".email-list"));
    const onTab = Boolean(target.closest?.(".tabs"));
    switch (e.key) {
      case "j":
        move(1);
        break;
      case "k":
        move(-1);
        break;
      case "ArrowDown":
        if (!inList) return;
        move(1);
        break;
      case "ArrowUp":
        if (!inList) return;
        move(-1);
        break;
      case "ArrowRight":
      case "ArrowLeft": {
        if (!onTab) return;
        const idx = FILTER_KEYS.indexOf(state.filter);
        const next = FILTER_KEYS[(idx + (e.key === "ArrowRight" ? 1 : -1) + FILTER_KEYS.length) % FILTER_KEYS.length];
        setFilter(next);
        document.querySelector(`.tab[data-filter="${next}"]`)?.focus();
        break;
      }
      case "1":
      case "2":
      case "3":
      case "4":
        setFilter(FILTER_KEYS[Number(e.key) - 1]);
        break;
      case "v":
        if (state.detail) setBodyView(state.bodyView === "clean" ? "raw" : "clean");
        break;
      case "t": {
        const status = state.detail?.triage?.status || "new";
        if (state.detail && (status === "new" || RETRIAGEABLE.has(status))) triageOne(state.detail.email.id);
        break;
      }
      case "e": {
        const editor = $("draft-editor");
        if (!editor || editor.readOnly) return;
        editor.focus();
        break;
      }
      case "a":
        approve();
        break;
      case "r":
        openReject();
        break;
      case "?":
        openHelp();
        break;
      default:
        return;
    }
    e.preventDefault();
  }

  function openHelp() {
    $("forget-key").hidden = !apiKey;
    $("help-dialog").showModal();
  }

  // ------------------------------------------------------------------ boot

  function refreshAll() {
    state.emailsSig = "";
    loadEmails();
    loadStats();
    if (state.selectedId) loadDetail(state.selectedId, { quiet: true });
  }

  function wire() {
    for (const tab of document.querySelectorAll(".tab")) {
      tab.addEventListener("click", () => setFilter(tab.dataset.filter));
    }
    $("triage-new").addEventListener("click", triageNew);
    $("help-btn").addEventListener("click", openHelp);
    $("dead-btn").addEventListener("click", openDeadLetters);
    $("source-close").addEventListener("click", () => closeSource(true));
    $("forget-key").addEventListener("click", () => {
      writeKey("");
      $("help-dialog").close();
      toast("API key forgotten in this browser.");
    });
    $("key-cancel").addEventListener("click", () => $("key-dialog").close(""));
    $("key-form").addEventListener("submit", (e) => {
      e.preventDefault();
      if (!$("key-input").value.trim()) return;
      $("key-dialog").close("ok");
    });
    $("reject-cancel").addEventListener("click", () => $("reject-dialog").close());
    $("reject-form").addEventListener("submit", (e) => {
      e.preventDefault();
      const reason = $("reject-reason").value.trim();
      if (!reason) {
        $("reject-reason").reportValidity();
        return;
      }
      $("reject-dialog").close();
      submitReview("reject", { reason });
    });
    document.addEventListener("keydown", onKeydown);
    window.addEventListener("beforeunload", (e) => {
      if (draftDirty()) e.preventDefault();
    });
    // Light background refresh so several reviewers see each other's work.
    setInterval(() => {
      if (document.visibilityState === "visible" && !state.triageRun && !state.busy) {
        loadEmails({ quiet: true });
        loadStats();
      }
    }, 30000);
  }

  async function boot() {
    wire();
    renderNothingSelected();
    await loadEmails();
    loadStats();
    const fromHash = decodeURIComponent(location.hash.slice(1));
    if (fromHash && state.emails.some((s) => s.id === fromHash)) selectEmail(fromHash);
  }

  boot();
})();

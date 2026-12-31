import { Viewer } from "./viewer.js";
import { ROOT, lang, num, preferred, say, setLanguage, t } from "./i18n.js";

const $ = (id) => document.getElementById(id);
const el = (tag, props = {}, ...children) => { const n = Object.assign(document.createElement(tag), props); n.append(...children); return n; };
const grams = (v) => `${num(v, v < 100 ? 1 : 0)} g`;

const SAMPLES = ["cosplay_mask", "demon_horn", "figurine", "puck_relief", "cup_with_handle", "internal_pocket"];
const SOFT = ["silicone", "duo", "tray"], ALL = [...SOFT, "rigid"];
const FIELDS = {
  copies: { label: "field.copies", unit: "", min: 1, max: 24, step: 1, value: 4, digits: 0, modes: ["tray"] },
  silicone_thickness_mm: { label: "field.thickness", unit: "mm", min: 4, max: 20, step: 0.5, value: 8, digits: 1, modes: SOFT, hint: "field.thickness_hint" },
  wall_mm: { label: "field.wall", unit: "mm", min: 4, max: 20, step: 0.5, value: 6, digits: 1, modes: ["rigid"] },
  shrinkage_pct: { label: "field.shrink", unit: "%", min: 0, max: 10, step: 0.1, value: 0, digits: 1, modes: ALL, hint: "field.shrink_hint" },
  clearance_mm: { label: "field.clearance", unit: "mm", min: 0.1, max: 0.6, step: 0.05, value: 0.25, digits: 2, modes: ["silicone", "rigid"], hint: "field.clearance_hint" },
  silicone_density: { label: "field.density_silicone", unit: "g/cm³", min: 0.9, max: 1.6, step: 0.01, value: 1.15, digits: 2, modes: SOFT },
  cast_density: { label: "field.density_cast", unit: "g/cm³", min: 0.7, max: 2.6, step: 0.05, value: 1.1, digits: 2, modes: ALL },
  stud_diameter_mm: { label: "field.stud_diameter", unit: "mm", min: 8, max: 24, step: 1, value: 14, digits: 0, modes: [] },
  stud_depth_mm: { label: "field.stud_depth", unit: "mm", min: 2, max: 8, step: 0.5, value: 5, digits: 1, modes: [] },
  wick_mm: { label: "field.wick", unit: "mm", min: 1.5, max: 5, step: 0.5, value: 2.5, digits: 1, modes: [] },
};
const BEDS = [180, 220, 256, 300, 350, 420];
const state = { file: null, job: null, kit: null, params: { mix_ratio: "1:1", silicone: "", centering_studs: false, cut_guide: true, hollow_core: true, candle: false, bed_mm: BEDS.includes(+localStorage.getItem("bed")) ? +localStorage.getItem("bed") : 220 }, cast: "", config: { silicones: {}, casts: {}, donate: [] }, mode: "silicone", unit: "mm", run: 0, upload: 0, computing: false, queued: null };
for (const [key, f] of Object.entries(FIELDS)) state.params[key] = f.value;

let viewer = null;
try { viewer = new Viewer($("view")); } catch { /* WebGL absent : l'application reste utilisable sans aperçu */ }
if (new URLSearchParams(location.search).has("debug")) window.__viewer = viewer;

// --- Moteur -------------------------------------------------------------------------------
let worker = null, asked = 0, ticking;
const waiting = new Map();

/** Une demande au moteur ; il est téléchargé à la première. */
function compute(action, ...args) {
  if (!worker) {
    worker = new Worker(new URL("engine.js", ROOT), { type: "module" });
    worker.onmessage = ({ data }) => {
      if ("progress" in data) { state.loading = data.progress < 100 ? data.progress : null; return paintBusy(); }
      const { resolve, reject } = waiting.get(data.id);
      waiting.delete(data.id);
      if (data.failure) { stopEngine(data.failure); reject(new Error(t(data.failure))); } // un moteur en panne n'est pas réutilisé
      else if (data.result.error) reject(new Error(say(data.result.error)));
      else resolve(data);
    };
    worker.onerror = () => stopEngine("err.engine");
  }
  return new Promise((resolve, reject) => { waiting.set(++asked, { resolve, reject }); worker.postMessage({ id: asked, action, args }); });
}

/** Arrête le moteur : seul moyen d'interrompre un calcul en cours. La pièce ouverte est perdue, il faut la rouvrir. */
function stopEngine(reason) {
  worker?.terminate();
  worker = state.loading = null;
  state.lost = true;
  for (const { reject } of waiting.values()) reject(new Error(t(reason)));
  waiting.clear();
}

/** Message d'attente ; au-delà de quelques secondes, il compte, pour montrer que le calcul avance. */
function busy(text) {
  clearInterval(ticking);
  state.busy = text;
  state.since = Date.now();
  if (text) ticking = setInterval(paintBusy, 1000);
  paintBusy();
}
function paintBusy() {
  const seconds = Math.round((Date.now() - state.since) / 1000);
  $("busy").hidden = !state.busy;
  $("busy-text").textContent = !state.busy ? "" : state.loading != null ? t("busy.engine", { n: state.loading }) : state.busy + (seconds > 4 ? ` ${seconds} s` : "");
}

const units = document.querySelectorAll("[data-unit]");
function setUnit(unit) { state.unit = unit; units.forEach((u) => { u.value = unit; }); }
units.forEach((u) => u.addEventListener("change", () => { setUnit(u.value); if (state.file) open(state.file); }));
setUnit("mm");

// --- Import -------------------------------------------------------------------------------
async function open(file) {
  const upload = ++state.upload;
  state.run++;
  $("upload-error").textContent = "";
  const extension = file.name.split(".").pop().toLowerCase();
  if (!["stl", "obj", "3mf"].includes(extension)) return fail(t("err.format"));
  if (file.size > 100 * 1024 * 1024) return fail(t("err.heavy"));
  state.file = file;
  if (waiting.size) stopEngine("err.crash"); // le calcul de la pièce précédente ne sert plus
  busy(t("busy.analyze"));
  try {
    const { result: job, files } = await compute("open", new Uint8Array(await file.arrayBuffer()), file.name, state.unit);
    if (upload !== state.upload) return;
    Object.assign(state, { job, kit: null, mode: job.recommended_mode, lost: false });
    document.body.dataset.state = "ready";
    scrollTo(0, 0);
    showAnalysis(job);
    viewer?.resize();
    viewer?.setPiece(files.piece.buffer);
    await generate(true);
  } catch (error) {
    if (upload === state.upload) fail(error.message);
  }
}

function fail(message) {
  busy("");
  goHome();
  $("upload-error").textContent = message;
}

function goHome() {
  state.job = state.kit = state.queued = null;
  state.run++;
  document.body.dataset.state = "empty";
  for (const id of ["saving", "viewbar"]) $(id).hidden = true;
  $("piece-line").replaceChildren();
  $("file").value = "";
}

function showAnalysis(job) {
  $("piece-line").replaceChildren(el("b", { textContent: job.name }), `${job.size_mm.map((v) => num(v, v < 20 ? 1 : 0)).join(" × ")} mm`);
  $("score").textContent = job.score;
  $("verdict").textContent = t(`verdict.${job.verdict}`);
  $("verdict-why").textContent = job.verdict === "rigid"
    ? t("why.rigid")
    : t(job.undercut_pct < 0.6 ? "why.straight" : "why.undercut", { pct: job.undercut_pct < 0.6 ? job.no_draft_pct : job.undercut_pct });
  document.querySelector(`[name=mode][value=${state.mode}]`).checked = true;
  drawFields();
}

// --- Réglages -----------------------------------------------------------------------------
function slider(key, f) {
  const output = el("output"), input = el("input", { type: "range", id: key, min: f.min, max: f.max, step: f.step, value: state.params[key] });
  const paint = () => {
    output.textContent = f.unit === "%" ? t("fmt.pct", { n: num(+input.value, f.digits) }) : `${num(+input.value, f.digits)} ${f.unit}`.trim();
    input.setAttribute("aria-valuetext", output.textContent);
    input.style.setProperty("--fill", `${(100 * (input.value - f.min)) / (f.max - f.min)}%`);
  };
  input.addEventListener("input", () => { state.params[key] = +input.value; detach(key); paint(); schedule(); });
  if (key === "stud_diameter_mm") input.addEventListener("change", () => { drawFields(); $(key).focus(); }); // la profondeur possible en dépend
  paint();
  const name = t(f.label);
  return el("div", { className: "field" }, el("label", { htmlFor: key }, name, output), input, ...(f.hint ? [el("small", { textContent: t(f.hint) })] : []));
}

/** Une bougie se coule en cire : on propose son retrait et sa densité, sans écraser un choix déjà fait. */
function waxByDefault(on) {
  if (on && !state.cast && !state.params.shrinkage_pct) setCast("paraffin");
  else if (!on && state.cast === "paraffin") setCast("");
}

/** Case à cocher et, une fois cochée, les réglages qui en dépendent. */
function option(key, label, hint, ...more) {
  const box = el("input", { type: "checkbox", id: key, checked: state.params[key] });
  box.addEventListener("change", () => { state.params[key] = box.checked; if (key === "candle") waxByDefault(box.checked); drawFields(); $(key).focus(); schedule(0); });
  return el("div", { className: "field option" }, el("label", {}, box, t(label)), el("small", { textContent: t(hint) }), ...(box.checked ? more : []));
}

function select(id, label, options, value, onChange, hint) {
  const list = el("select", { id }, ...options.map(([v, text]) => el("option", { value: v, textContent: text, selected: v === value })));
  list.addEventListener("change", () => { onChange(list.value); drawFields(); $(id).focus(); schedule(0); });
  return el("div", { className: "field ratio" }, el("label", { htmlFor: id }, t(label)), list, ...(hint ? [el("small", { textContent: t(hint) })] : []));
}

/** Matière coulée : fixe densité et retrait. */
function setCast(name) {
  state.cast = name;
  const [density, shrink] = state.config.casts[name] || [FIELDS.cast_density.value, 0];
  state.params.cast_density = density;
  state.params.shrinkage_pct = shrink;
}

/** Un réglage repris à la main n'est plus celui du produit choisi. */
function detach(key) {
  if (["silicone_density", "mix_ratio"].includes(key) && state.params.silicone) { state.params.silicone = ""; $("silicone").value = ""; }
  if (["shrinkage_pct", "cast_density"].includes(key) && state.cast) { state.cast = ""; $("cast").value = ""; }
}

function drawFields() {
  const p = state.params, { silicones, casts } = state.config, soft = state.mode !== "rigid";
  const custom = ["", t("field.custom")];
  const materials = [];
  if (soft) {
    materials.push(select("silicone", "field.silicone", [custom, ...Object.entries(silicones).map(([id, [name]]) => [id, name])], p.silicone, (id) => {
      p.silicone = id;
      if (id) [, p.silicone_density, p.mix_ratio] = silicones[id];
    }));
  }
  materials.push(select("cast", "field.cast", [custom, ...Object.keys(casts).map((id) => [id, t(`cast.${id}`)])], state.cast, setCast, "field.cast_hint"));
  const nodes = Object.entries(FIELDS).filter(([, f]) => f.modes.includes(state.mode)).map(([key, f]) => slider(key, f));
  const options = [];
  if (state.mode === "silicone") {
    const deepest = Math.min(FIELDS.stud_depth_mm.max, p.stud_diameter_mm / 2 - 1);  // flanc à 45° : un plot étroit ne peut pas être profond
    p.stud_depth_mm = Math.min(p.stud_depth_mm, deepest);
    options.push(
      option("hollow_core", "field.core", "field.core_hint"),
      option("cut_guide", "field.cut_guide", "field.cut_guide_hint"),
      option("centering_studs", "field.studs", "field.studs_hint", slider("stud_diameter_mm", FIELDS.stud_diameter_mm), slider("stud_depth_mm", { ...FIELDS.stud_depth_mm, max: deepest })));
  }
  if (state.mode === "silicone" || state.mode === "tray") {
    options.push(option("candle", "field.candle", "field.candle_hint", slider("wick_mm", FIELDS.wick_mm)));
  }
  if (soft) {
    const segments = el("div", { className: "segments" });
    segments.setAttribute("role", "radiogroup");
    segments.setAttribute("aria-label", t("field.ratio"));
    for (const ratio of new Set(["1:1", "10:1", p.mix_ratio])) {
      const input = el("input", { type: "radio", name: "ratio", value: ratio, checked: p.mix_ratio === ratio });
      input.addEventListener("change", () => { p.mix_ratio = ratio; detach("mix_ratio"); schedule(0); });
      segments.append(el("label", {}, input, el("span", { textContent: ratio })));
    }
    nodes.push(el("div", { className: "field ratio" }, t("field.ratio"), segments));
  }
  const bed = el("select", { id: "bed_mm" }, ...BEDS.map((b) => el("option", { value: b, textContent: `${b} mm`, selected: b === p.bed_mm })));
  bed.addEventListener("change", () => { p.bed_mm = +bed.value; localStorage.setItem("bed", bed.value); schedule(0); });
  nodes.push(el("div", { className: "field ratio" }, el("label", { htmlFor: "bed_mm" }, t("field.bed")), bed));
  $("sliders").replaceChildren(...nodes.splice(0, state.mode === "tray" ? 2 : 1), ...options, ...materials, ...nodes);
}

let timer;
function schedule(delay = 380) {
  document.body.classList.add("stale");
  $("download").disabled = true;
  clearTimeout(timer);
  timer = setTimeout(() => generate(false), delay);
}

// --- Génération ---------------------------------------------------------------------------
async function generate(reframe) {
  if (!state.job) return;
  clearTimeout(timer);
  const run = ++state.run;
  if (state.computing) { state.queued = Boolean(reframe || state.queued); return; } // un seul calcul à la fois, le dernier réglage gagne
  state.computing = true;
  document.body.classList.add("stale");
  $("download").disabled = true;
  $("kit-error").textContent = "";
  busy(t("busy.mold"));
  try {
    if (state.lost) { // le moteur a dû redémarrer : il reprend la pièce avant de calculer
      await compute("open", new Uint8Array(await state.file.arrayBuffer()), state.file.name, state.unit);
      state.lost = false;
    }
    const { result: kit, files } = await compute("build", JSON.stringify({ mode: state.mode, ...state.params }), lang, state.config.url);
    if (run === state.run) present(kit, files, reframe);
  } catch (error) {
    if (run !== state.run) return;
    busy("");
    $("kit-error").textContent = error.message;
  } finally {
    state.computing = false;
    if (state.queued !== null) { const next = state.queued; state.queued = null; generate(next); }
  }
}

function present(kit, { zip, ...previews }, reframe) {
  const modeChanged = state.kit && state.kit.mode !== kit.mode;
  state.kit = kit;
  state.zip = new Blob([zip], { type: "application/zip" });
  if (viewer && (modeChanged || reframe)) press("silicone", kit.mode === "duo" || kit.mode === "tray");  // là, le silicone ne cache pas la pièce
  viewer?.setKit(kit, Object.fromEntries(Object.entries(previews).map(([name, bytes]) => [name, bytes.buffer])));
  if (reframe || modeChanged || viewer?.framed) viewer?.frame();
  showKit(kit);
  document.body.classList.remove("stale");
  $("download").disabled = false;
  busy("");
}

function showKit(kit) {
  const s = kit.stats, silicone = kit.mode === "silicone", soft = kit.mode !== "rigid";
  $("viewbar").hidden = !viewer;
  $("saving").hidden = !silicone;
  $("toggle-silicone").hidden = !soft;
  $("toggle-box").hidden = !silicone;
  $("toggle-undercut").hidden = state.job.verdict === "rigid" || kit.mode === "tray";
  const facts = [];
  let weigh;
  if (silicone) {
    const worth = s.saved_pct >= 15;
    $("saving").classList.toggle("compact", !worth);
    $("saving-pct").textContent = worth ? `−${t("fmt.pct", { n: s.saved_pct })}` : grams(s.silicone_mass_g);
    $("saving-text").textContent = t(worth ? "saving.worth" : "saving.compact", { g: grams(s.saved_g) });
    $("bar-box").style.width = "100%";
    $("bar-kit").style.width = `${Math.min(100, 100 - s.saved_pct)}%`;
    $("bar-box-text").textContent = grams(s.naive_mass_g);
    $("bar-kit-text").textContent = grams(s.silicone_mass_g);
    facts.push([t("fact.screws"), t("fact.screws_value", { n: s.screws })], ...(s.studs ? [[t("field.studs"), `${s.studs} × Ø${num(s.stud_mm[0])} × ${num(s.stud_mm[1], 1)} mm`]] : []));
  }
  if (soft) {
    weigh = el("div", { className: "weigh" },
      el("div", {}, t("mix.a"), el("strong", { textContent: grams(s.mix_a_g) })),
      el("div", {}, t("mix.b"), el("strong", { textContent: grams(s.mix_b_g) })),
      el("small", { textContent: t("mix.note") }));
  } else {
    weigh = el("div", { className: "weigh" }, el("div", {}, t("fact.cast"), el("strong", { textContent: `${num(s.cast_volume_cm3, 1)} cm³` })), el("div", {}, t("fact.mass"), el("strong", { textContent: grams(s.cast_mass_g) })));
  }
  if (s.sprues) facts.push([t("fact.vents"), `${s.sprues} / ${s.vents}`]);
  facts.push([t("fact.outer"), `${s.outer_mm.map((v) => num(v)).join(" × ")} mm`], [t("fact.filament"), grams(s.filament_g)], ...(silicone ? [[t("fact.master"), grams(s.master_g)]] : []),
    ...(soft ? [[t("fact.after"), `${kit.mode === "tray" ? `${s.copies} × ` : ""}${num(kit.mode === "duo" ? s.cast_volume_cm3 : s.part_volume_cm3, 1)} cm³`]] : []));
  $("results").replaceChildren(weigh, el("dl", { className: "facts" }, ...facts.flatMap(([k, v]) => [el("dt", { textContent: k }), el("dd", { textContent: v })])));

  const notes = [...state.job.warnings, ...kit.warnings, ...state.job.repairs];
  $("notes").hidden = !notes.length;
  $("notes").querySelector("summary").textContent = t("notes.count", { n: notes.length });
  $("notes").querySelector("ul").replaceChildren(...notes.map((n) => el("li", { textContent: say(n) })));
  $("contents").replaceChildren(
    el("li", { textContent: t("contents.files", { n: kit.parts.length }) }),
    el("li", { textContent: t("contents.pdf") }),
    ...(silicone && state.params.shrinkage_pct ? [el("li", { textContent: t("contents.master") })] : []),
    ...(s.sprues ? [el("li", { textContent: t("contents.keys") })] : []));
}

// --- Téléchargement, dons et partage ------------------------------------------------------
$("download").addEventListener("click", () => {
  const link = el("a", { href: URL.createObjectURL(state.zip), download: state.kit.filename });
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 60_000);
  thank(t("done.title"), t("done.text"));
});

function thank(title, text) {
  $("thanks-title").textContent = title;
  $("thanks-text").textContent = text;
  const { donate } = state.config, share = el("div", { className: "links" });
  fillShare(share);
  $("thanks-ways").replaceChildren(
    ...(donate.length ? [el("p", { textContent: t("support.donate") }), el("div", { className: "links" }, ...donate.map((d) => outside(d.url, d.name, "primary")))] : []),
    el("p", { textContent: t("support.share") }), share);
  $("thanks").showModal();
}
$("support-open").addEventListener("click", () => thank(t("support.title"), ""));
$("thanks-close").addEventListener("click", () => $("thanks").close());

const outside = (href, textContent, look = "quiet") => el("a", { className: `button ${look}`, href, textContent, target: "_blank", rel: "noopener" });

/** Simples liens : aucun bouton de réseau social, donc aucun traceur. */
function fillShare(box) {
  const { url = ROOT.href, repository } = state.config, link = encodeURIComponent(url), title = encodeURIComponent(t("meta.title"));
  const copy = el("button", { type: "button", className: "button quiet", textContent: t("support.copy") });
  copy.addEventListener("click", async () => { await navigator.clipboard.writeText(url); copy.textContent = t("support.copied"); });
  box.replaceChildren(copy,
    outside(`https://www.reddit.com/submit?url=${link}&title=${title}`, "Reddit"),
    outside(`https://www.facebook.com/sharer/sharer.php?u=${link}`, "Facebook"),
    outside(`https://wa.me/?text=${title}%20${link}`, "WhatsApp"),
    ...(repository ? [outside(`${repository}/discussions`, t("support.show"))] : []));
}

// --- Commandes ----------------------------------------------------------------------------
$("file").addEventListener("change", (e) => { if (e.target.files[0]) open(e.target.files[0]); });
$("new-file").addEventListener("click", () => { state.upload++; busy(""); goHome(); state.file = null; $("upload-error").textContent = ""; });
document.querySelectorAll("[name=mode]").forEach((r) => r.addEventListener("change", () => { state.mode = r.value; drawFields(); generate(false); }));
$("sliders").addEventListener("submit", (e) => e.preventDefault());

const explode = $("explode");
const spread = () => { explode.style.setProperty("--fill", `${explode.value}%`); if (viewer) { viewer.spread = explode.value / 100; viewer.framed && viewer.parts.size ? viewer.frame() : viewer.apply(); } };
explode.addEventListener("input", spread);
spread();
function press(key, on) { $(`toggle-${key}`).setAttribute("aria-pressed", on); viewer.show[key] = on; }
for (const key of ["alone", "undercut", "silicone", "box"]) {
  $(`toggle-${key}`).addEventListener("click", () => {
    press(key, !viewer.show[key]);
    viewer.framed ? viewer.frame() : viewer.apply();
  });
}
$("reset-view").addEventListener("click", () => viewer.frame());

let depth = 0;
const hasFile = (e) => [...(e.dataTransfer?.types || [])].includes("Files");
addEventListener("dragenter", (e) => { if (hasFile(e)) { depth++; $("dropveil").hidden = false; } });
addEventListener("dragleave", (e) => { if (hasFile(e) && --depth <= 0) { depth = 0; $("dropveil").hidden = true; } });
addEventListener("dragover", (e) => { if (hasFile(e)) e.preventDefault(); });
addEventListener("drop", (e) => {
  if (!hasFile(e)) return;
  e.preventDefault();
  depth = 0;
  $("dropveil").hidden = true;
  if (e.dataTransfer.files[0]) open(e.dataTransfer.files[0]);
});

function drawSamples() {
  $("samples").replaceChildren(...SAMPLES.map((name) => {
    const label = t(`sample.${name}`);
    const button = el("button", { type: "button", className: "sample" }, el("img", { src: new URL(`thumbs/${name}.png`, ROOT), alt: "", width: 116, height: 116 }), label);
    button.addEventListener("click", async () => {
      busy(t("busy.sample"));
      try {
        setUnit("mm");
        const response = await fetch(new URL(`samples/${name}.stl`, ROOT));
        if (!response.ok) throw new Error(response.status);
        await open(new File([await response.blob()], `${label}.stl`));
      } catch { fail(t("err.engine")); }
    });
    return button;
  }));
}

// --- Langue -------------------------------------------------------------------------------
function redraw() {
  $("language").value = lang;
  drawSamples();
  fillShare(document.querySelector("[data-share]"));
  $("upload-error").textContent = $("kit-error").textContent = "";
  if (state.job) showAnalysis(state.job);
  if (state.kit) showKit(state.kit);
}
$("language").addEventListener("change", async (e) => {
  try { await setLanguage(e.target.value); } catch { $("language").value = lang; return; }
  localStorage.setItem("lang", lang);
  redraw();
  if (state.job) generate(false); // l'écran est déjà traduit ; la fiche PDF et la notice se refont
});

await fetch(new URL("config.json", ROOT), { cache: "no-cache" }).then((r) => r.json()).then((c) => { state.config = c; }).catch(() => {});
await setLanguage(preferred()).catch(() => setLanguage("en"));
localStorage.setItem("lang", lang);
redraw();

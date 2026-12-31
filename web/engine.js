/** Moteur de calcul, dans un fil séparé : le même code Python que les tests, exécuté par le navigateur.
 *  Reçoit { id, action, args } ; répond { id, result, files } ou { id, failure }. Rien n'est envoyé sur le réseau. */
const ROOT = new URL("./", import.meta.url);
const download = self.fetch;
let config, loaded = 0, shown = -1;

/** Compte les octets reçus pour la barre de progression, et refuse toute autre adresse que celle du site. */
self.fetch = async (target, options) => {
  if (new URL(target.url ?? target, ROOT).origin !== ROOT.origin) throw new Error("Adresse extérieure refusée");
  const response = await download(target, options);
  if (!response.ok || !response.body) return response;
  const counter = new TransformStream({ transform(chunk, out) {
    loaded += chunk.byteLength;
    const percent = Math.min(99, Math.floor((100 * loaded) / (config?.engine.bytes || Infinity)));
    if (percent !== shown) postMessage({ progress: (shown = percent) });
    out.enqueue(chunk);
  } });
  return new Response(response.body.pipeThrough(counter), { status: response.status, headers: response.headers });
};

async function start() {
  config = await (await fetch(new URL("config.json", ROOT), { cache: "no-cache" })).json();
  const folder = new URL(config.engine.folder, ROOT);
  const { loadPyodide } = await import(new URL("pyodide.mjs", folder));
  const [python, app] = await Promise.all([
    loadPyodide({ indexURL: folder.href, packages: config.engine.packages }),
    fetch(new URL(config.engine.app, ROOT)).then((r) => { if (!r.ok) throw new Error(r.status); return r.arrayBuffer(); }),
  ]);
  python.unpackArchive(app, "zip", { extractDir: "/app" });
  python.runPython("import sys; sys.path.insert(0, '/app')");
  const answer = python.runPython("from core.session import answer; answer");
  postMessage({ progress: 100 });
  return answer;
}

let engine, queue = Promise.resolve();
async function run({ id, action, args }) {
  let answer;
  try { answer = await (engine ??= start()); } catch (error) { console.warn(error); return postMessage({ id, failure: "err.engine" }); }
  try {
    const reply = answer(action, ...args);
    const [text, files] = reply.toJs({ create_pyproxies: false, dict_converter: Object.fromEntries });
    reply.destroy();
    const result = JSON.parse(text);
    postMessage({ id, result, files }, Object.values(files).map((f) => f.buffer));
  } catch (error) {
    console.warn(error);
    postMessage({ id, failure: /memory|allocat/i.test(String(error)) ? "err.memory" : "err.crash" });
  }
}
onmessage = ({ data }) => { queue = queue.then(() => run(data)); };

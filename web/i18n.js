/** Textes du site : catalogues locales/<langue>.json, partagés avec la fiche PDF. Anglais par défaut. */
export const LANGUAGES = { en: "English", fr: "Français", es: "Español", de: "Deutsch", it: "Italiano", pt: "Português", nl: "Nederlands", pl: "Polski", ru: "Русский", zh: "简体中文", ja: "日本語", ko: "한국어" };

/** Racine du site : il peut vivre dans un sous-dossier de l'hébergeur. */
export const ROOT = new URL("./", import.meta.url);
let words = {}, asked;
export let lang = "en";

export function num(value, digits = 0) {
  const [whole, decimals] = Math.abs(value).toFixed(digits).split(".");
  const grouped = whole.replace(/\B(?=(\d{3})+$)/g, words["num.group"]);
  return (value < 0 ? "−" : "") + grouped + (decimals ? words["num.decimal"] + decimals : "");
}

/** Texte d'une clé ; les valeurs suivent les mêmes règles que core/i18n.py. */
export function t(key, values = {}) {
  return (words[key] ?? key).replace(/\{(\w+)(?::(\d))?\}/g, (_, name, digits) => {
    const value = values[name];
    if (Array.isArray(value)) return value.map(say).join(words["list.comma"]);
    return typeof value === "number" ? num(value, +(digits || 0)) : say(value);
  });
}

/** Message venu du moteur : { key, values }, ou texte déjà écrit. */
export const say = (message) => (message && typeof message === "object" ? t(message.key, message.values) : String(message ?? ""));

function apply() {
  document.documentElement.lang = lang === "zh" ? "zh-Hans" : lang;
  history.replaceState(null, "", ROOT.pathname + (lang === "en" ? "" : `${lang}/`) + location.search + location.hash);
  for (const link of document.querySelectorAll("[data-en]")) link.href = lang === "fr" ? link.dataset.fr : link.dataset.en; // pages écrites en français et en anglais
  document.querySelector("[data-home]").href = location.pathname;
  document.title = t("meta.title");
  document.querySelector("meta[name=description]").content = t("meta.description");
  for (const node of document.querySelectorAll("[data-t]")) node.textContent = t(node.dataset.t, { n: +node.dataset.n });
  for (const node of document.querySelectorAll("[data-t-label]")) node.setAttribute("aria-label", t(node.dataset.tLabel));
}

export async function setLanguage(code) {
  const wanted = code in LANGUAGES ? code : "en";
  asked = wanted;
  const response = await fetch(new URL(`locales/${wanted}.json`, ROOT));
  if (!response.ok) throw new Error(`locales/${wanted}.json: ${response.status}`);
  const next = await response.json();
  if (asked !== wanted) return; // une autre langue a été choisie entre-temps
  words = next;
  lang = wanted;
  apply();
}

/** Langue de l'adresse (/fr/), sinon le dernier choix du visiteur, sinon l'anglais. */
export const preferred = () => location.pathname.slice(ROOT.pathname.length).split("/")[0] || localStorage.getItem("lang") || "en";

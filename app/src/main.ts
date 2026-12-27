import "@fontsource-variable/noto-sans-tc";
import "./style.css";
import { connect } from "./core";
import type { FromCore } from "./protocol";
import { mode, order, screen, whyLine, type Mode, type State } from "./screen";
import { tileEl } from "./tiles";

const $ = <T extends HTMLElement = HTMLElement>(q: string) => document.querySelector<T>(q)!;
const icon = (d: string) => `<svg viewBox="0 0 16 16" aria-hidden="true"><path d="${d}"/></svg>`;
const STOP = "M4.5 4.5h7v7h-7z";

const state: State = { core: "starting", canAuto: true, view: null, why: "" };
let compact = new URLSearchParams(location.search).has("compact");
/** the mode asked for, until the core reports it */
let wish: Mode = localStorage.getItem("mode") === "off" ? "off" : "suggest"; // auto-play never starts by itself

const MODES: [Mode, string, string][] = [
  ["off", "關閉", "只連著遊戲，不給建議"],
  ["suggest", "建議出牌", "你自己打，這裡告訴你該打哪張"],
  ["auto", "自動打牌", "替你操作滑鼠，只限友人房對電腦"],
];

function set(m: Mode) {
  wish = m;
  state.why = "";
  if (m !== "auto") localStorage.setItem("mode", m);
  if (m === "off") shell.send({ cmd: "stop" });
  else {
    shell.send({ cmd: "suggest", on: true });
    shell.send({ cmd: "auto", on: m === "auto" });
  }
  draw();
}

function shape(small: boolean) {
  compact = small;
  shell.shape(small);
  draw();
}

function restart() {
  Object.assign(state, { core: "starting", view: null, why: "" });
  if (wish === "auto") wish = "suggest";
  shell.start();
  draw();
}

function got(m: FromCore) {
  if (m.type === "ready") {
    state.core = "running";
    state.canAuto = m.auto;
    set(wish);
  } else if (m.type === "view") {
    // effects cover the room's label now and then: at the same table it is still the same room
    const before = state.view;
    if (m.playing && before?.playing && m.room === "unknown") m.room = before.room;
    state.view = m;
  }
  else if (m.type === "auto") {
    state.why = m.code;
    if (!m.on && wish === "auto") wish = "suggest";
  } else if (m.type === "exit" || (m.type === "error" && state.core === "starting")) state.core = "gone";
  else console.warn("core:", m);
  draw();
}

const drawn: Record<string, string> = {};
/** Redraws a part only when what it shows changed, so that nothing flickers and transitions can run. */
function part(name: string, data: unknown, make: () => void) {
  const key = JSON.stringify(data);
  if (drawn[name] === key) return;
  drawn[name] = key;
  make();
}

function draw() {
  const s = screen(state);
  const m = mode(state.view);
  const gone = state.core === "gone";
  const root = document.documentElement.dataset;
  root.shape = compact ? "capsule" : "window";
  root.mode = m;
  root.tone = s.tone;

  $("#link").textContent = s.link;
  part("words", [s.title, s.sub], () => {
    $("h1").textContent = s.title;
    $("#words p").textContent = s.sub;
  });
  part("art", [s.art, s.called], () =>
    $("#art").replaceChildren(...s.art.map((t, i) => tileEl(t, i === s.called && s.art.length > 1 ? "called" : ""))));
  part("alts", s.alts, () =>
    $("#alts").replaceChildren(...(s.alts.length ? [label("其次")] : []), ...s.alts.slice(0, 2).map((a) => {
      const el = document.createElement("span");
      el.className = "alt";
      el.title = "線越長，跟最好的那張越接近";
      const bar = document.createElement("i");
      bar.style.setProperty("--k", String(Math.min(1, a.weight)));
      el.append(tileEl(a.tile), bar);
      return el;
    })));
  part("hand", [s.hand, s.drawn, s.cut], () => {
    const tiles = [...s.hand].sort(order);
    if (s.drawn) {
      const i = tiles.indexOf(s.drawn);
      if (i >= 0 && s.hand.length % 3 === 2) tiles.splice(i, 1); // the drawn tile stands apart
      tiles.push(s.drawn);
    }
    const at = s.cut === null ? -1 : s.cut === s.drawn ? tiles.length - 1 : tiles.indexOf(s.cut);
    $("#hand").replaceChildren(...tiles.map((t, i) =>
      tileEl(t, `${i === at ? "cut" : ""} ${s.drawn && i === tiles.length - 1 ? "drawn" : ""}`)));
    $("#hand").classList.toggle("marked", at >= 0);
  });
  const shown = state.core === "running" ? m : wish;
  for (const [id] of MODES) {
    const b = $<HTMLButtonElement>(`#mode-${id}`);
    b.setAttribute("aria-checked", String(id === shown));
    b.tabIndex = id === shown ? 0 : -1;
    b.disabled = state.core !== "running" || (id === "auto" && (!state.canAuto || !!state.view?.sanma));
  }
  $("#modes").style.setProperty("--at", String(MODES.findIndex(([id]) => id === shown)));
  $("#about").textContent = whyLine(state.why) || MODES.find(([id]) => id === shown)![2];
  part("stop", [gone, compact, m], () => {
    $("#stop").innerHTML = gone ? (compact ? "重啟" : "重新啟動") : compact ? icon(STOP) : `${icon(STOP)}停止自動打牌<kbd>F6</kbd>`;
    $("#stop").setAttribute("aria-label", gone ? "重新啟動" : "停止自動打牌");
  });
  $("#stop").hidden = !(gone || m === "auto");
  $("footer").hidden = gone || m === "auto";
}

function label(text: string) {
  const el = document.createElement("span");
  el.textContent = text;
  return el;
}

$("#shrink").innerHTML = icon("M9.5 3v3.5H13M3 9.5h3.5V13M9.5 6.5 13.5 2.5M6.5 9.5l-4 4");
$("#grow").innerHTML = icon("M10 2.5h3.5V6M6 13.5H2.5V10M13.5 2.5l-4 4M2.5 13.5l4-4");
$("#min").innerHTML = icon("M3 8h10");
$("#close").innerHTML = icon("m3.5 3.5 9 9m0-9-9 9");
$("#modes").replaceChildren(...MODES.map(([id, name]) => {
  const b = document.createElement("button");
  b.id = `mode-${id}`;
  b.setAttribute("role", "radio");
  b.textContent = name;
  b.onclick = () => set(id);
  return b;
}));
$("#modes").onkeydown = (e) => {
  const step = { ArrowLeft: -1, ArrowRight: 1 }[e.key];
  if (!step) return;
  const all = [...document.querySelectorAll<HTMLButtonElement>("#modes button:not(:disabled)")];
  const next = all[all.indexOf(e.target as HTMLButtonElement) + step];
  next?.focus();
  // auto-play takes the mouse: arrows only move there, Enter or a click switches it on
  if (next && next.id !== "mode-auto") next.click();
};

const shell = await connect(got, (k) => {
  if (k === "shape") shape(!compact);
  else if (state.core === "running") set(mode(state.view) === "auto" ? "suggest" : "auto");
});
$("#shrink").onclick = () => shape(true);
$("#grow").onclick = () => shape(false);
$("#min").onclick = () => shell.minimize();
$("#close").onclick = () => shell.close();
$("#stop").onclick = () => (state.core === "gone" ? restart() : set("suggest"));
document.addEventListener("contextmenu", (e) => e.preventDefault());
draw();
shell.start();

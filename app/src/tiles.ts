/** Tiles by their mjai name ("5mr" = red five). Artwork: FluffyStuff/riichi-mahjong-tiles, public domain (CC0). */
const urls = import.meta.glob<string>("./tiles/*.svg", { eager: true, query: "?url", import: "default" });

const HONOURS: Record<string, [file: string, name: string]> = {
  E: ["Ton", "東"], S: ["Nan", "南"], W: ["Shaa", "西"], N: ["Pei", "北"],
  P: ["Haku", "白"], F: ["Hatsu", "發"], C: ["Chun", "中"],
};
const SUITS: Record<string, [file: string, name: string]> = { m: ["Man", "萬"], p: ["Pin", "筒"], s: ["Sou", "索"] };

export function tileName(t: string): string {
  if (HONOURS[t]) return HONOURS[t][1];
  return (t[2] === "r" ? "赤" : "") + "一二三四五六七八九"[+t[0] - 1] + SUITS[t[1]][1];
}

function url(t: string): string {
  const file = HONOURS[t]?.[0] ?? SUITS[t[1]][0] + t[0] + (t[2] === "r" ? "-Dora" : "");
  return urls[`./tiles/${file}.svg`];
}

/** A tile; without a name it lies face down. */
export function tileEl(t: string | null, cls = ""): HTMLElement {
  const el = document.createElement("span");
  el.className = `tile ${t ? "" : "back"} ${t === "P" ? "haku" : ""} ${cls}`;
  if (t) {
    const img = document.createElement("img");
    img.src = url(t);
    img.alt = tileName(t);
    img.draggable = false;
    el.append(img);
  }
  return el;
}

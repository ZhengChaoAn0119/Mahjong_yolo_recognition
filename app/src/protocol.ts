/** What core_service.py sends (see its header and src/view.py). */
export interface Pick {
  action: "discard" | "riichi" | "tsumo" | "kan" | "abort" | "chi" | "pon" | "ron" | "pass";
  tile?: string | null;
  tsumogiri?: boolean;
  score?: number;
  target?: string;
  /** the whole called set, the called tile included */
  set?: string[];
  then?: string | null;
  alts: { tile: string; score: number }[];
}
export interface View {
  type: "view";
  game: "found" | "missing";
  playing: boolean;
  room: "friend" | "ranked" | "unknown";
  sanma: boolean;
  riichi: boolean;
  my_turn: boolean;
  hand: string[];
  drawn: string | null;
  pick: Pick | null;
  problem: "advice_failed" | "read_failed" | null;
  suggest: boolean;
  auto: boolean;
  auto_next: boolean;
  /** auto-play is limited to friend rooms; false only by the developer's file */
  guard?: boolean;
  /** the developer's recording is running (dev_settings.json), never in the packaged app */
  rec?: boolean;
}
export type Reason = "" | "ranked" | "lost_focus" | "error" | "no_model" | "covered";
export type FromCore =
  | View
  | { type: "ready"; protocol: number; advisor: string; auto: boolean }
  | { type: "auto"; on: boolean; code: Reason; text: string }
  | { type: "error"; text: string }
  | { type: "exit" };
export type ToCore = { cmd: "suggest" | "auto"; on: boolean } | { cmd: "stop" | "quit" };

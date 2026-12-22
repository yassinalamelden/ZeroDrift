// Types of public/data/*.json, written by `python -m scripts.build_site_data` from results/*.csv and the model.
import siteJson from "@/public/data/site.json";

export type Model = "zerodrift" | "lgbm";
export type Pair = Record<Model, number>;

export interface ResultRow { key: string; label: string; note: string; format: "pct2" | "dec4"; values: Pair; winner: Model }
export interface Weekly { weeks: number[]; dip_week: number; models: Record<Model, { week: number[]; tpr_at_1fpr: number[]; fpr: number[]; f1: number[] }> }
export interface Block { test_weeks: string; tpr_at_1fpr: number; fpr: number }
export interface Diff { run?: string; label?: string; diff: number; ci_low: number; ci_high: number; p_holm: number | null; weeks: number }
export interface Run { tpr_at_1fpr: number; fpr: number; labels: number; seeds: number }
export interface Group { grouping: string; group: string; files: number; detected_zerodrift: number; detected_lgbm: number }

export interface HeroFile {
  split: string; row: number; sha256: string; family: string | null; week: number; truth: number; probability: number;
  flagged: boolean; label: string; lgbm?: { probability: number; flagged: boolean };
}

export interface Site {
  results: Record<string, { name: string; rows: ResultRow[]; lgbm_official_tpr_at_1fpr: number; zerodrift_threshold: number }>;
  weekly: Record<string, Weekly>;
  horizon: {
    old: Record<Model, Block[]>; recent: Record<Model, Block[]>;
    worst_block: { test_weeks: string; fpr: Pair };
    retrain: { test_weeks: string; fpr_before: Pair; fpr_after: Pair };
  };
  drift_cause: { baseline_fpr: number; shock_fpr: number; k: number; fraction_removed: number; controls: number; controls_beaten: number; empirical_p: number };
  continual: { frozen: Run; updated: Run; threshold_only: Run; headline: Diff; headline_fpr: Diff; bars: (Diff & { run: string; label: string })[]; shuffled: Diff };
  challenge: { groups: Group[]; summary: Record<string, number | string> } | null;
  safety: string;
  sources: Record<string, string>;
  hero: HeroFile[];
  model: { run: string; file_type: string; file_type_name: string; threshold_logit: number; threshold: number; counts: Record<string, number> };
}

export const site = siteJson as unknown as Site;

// ---- map.json ----
export interface MapPart { x: number[]; y: number[]; label: number[]; row: number[]; week: number[]; family: (string | null)[]; logit: number[]; group?: number[]; flagged?: boolean[] }
export interface MapData { threshold: number; families: string[]; train: MapPart; test: MapPart; challenge: MapPart }

// ---- explorer.json ----
export type Outcome = "missed" | "caught" | "false alarm" | "correct";
export interface Neighbour { similarity: number; label: string; family: string; week: number }
export interface FileResult {
  split: "test" | "challenge"; row: number; sha256: string; family: string | null; week: number;
  truth: 0 | 1; probability: number; logit: number; flagged: boolean; outcome: Outcome;
  neighbours: Neighbour[]; malware_neighbours: number; position?: [number, number]; neighbour_positions?: [number, number][];
  lgbm?: { probability: number; flagged: boolean };
  antivirus?: { detected: number; engines: number; signed: boolean };
}
export interface WhatIf { fpr: number; threshold_logit: number; threshold: number; test_tpr: number; test_fpr: number; challenge_detection: number }
export interface ExplorerData {
  info: { run: string; file_type: string; threshold: number; threshold_logit: number; counts: Record<string, number>; has_lgbm: boolean };
  kinds: string[];
  lists: Record<string, string[][]>;
  files: Record<string, FileResult>;
  whatif: WhatIf[];
}

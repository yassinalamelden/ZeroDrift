// Number formats used across the site. Every number shown comes from public/data/*.json.

export const pct = (x: number, d = 1) => `${(100 * x).toFixed(d)}%`;
export const prob = (x: number) => (x < 0.001 ? "<0.1%" : x > 0.999 ? ">99.9%" : pct(x));
export const p2 = (x: number) => (x < 0.005 ? "<0.01" : x > 0.995 ? ">0.99" : x.toFixed(2));
export const pts = (x: number, d = 1) => `${x >= 0 ? "+" : "−"}${Math.abs(100 * x).toFixed(d)}`;
export const typeName = (t: string) => (t === "Dot_Net" ? ".NET" : t);
export const shortSha = (s?: string | null) => (s ? s.slice(0, 10) : "unknown file");

/** Base path of the deployed site ("" locally, "/ZeroDrift" on GitHub Pages), for plain <img> and fetch URLs. */
export const BASE = process.env.NEXT_PUBLIC_BASE_PATH || "";
export const asset = (path: string) => `${BASE}${path}`;

export const REPO = "https://github.com/yassinalamelden/ZeroDrift";
export const REPORT_URL = `${REPO}/blob/main/report/ZeroDrift_Report.pdf`;

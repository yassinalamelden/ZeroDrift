// Fails if the built story page shows a result number that is not in public/data/site.json.
// Run after `next build`: node scripts/check-numbers.mjs
//
// It reads the text of out/index.html, finds every percentage and every decimal number, and checks each one against
// the values of site.json formatted the ways the page formats them (percent with 0-2 decimals, plain with 0-4
// decimals, points). Numbers that are part of the method rather than results (the 1% FPR operating point, the label
// budgets, week numbers in labels) are listed in FIXED.
import { readFileSync } from "node:fs";

const site = JSON.parse(readFileSync(new URL("../public/data/site.json", import.meta.url), "utf8"));
const html = readFileSync(new URL("../out/index.html", import.meta.url), "utf8");

// method constants that appear in labels: operating points, label budgets, CI level, thresholds named in the copy
const FIXED = new Set(["1%", "0.1%", "2.5%", "5%", "10%", "97.5%", "95%", "0.1", "1.0", "0.5"]);

const allowed = new Set(FIXED);
(function walk(v) {
  if (typeof v === "number") {
    for (let d = 0; d <= 2; d++) allowed.add(`${(100 * v).toFixed(d)}%`);
    for (let d = 0; d <= 4; d++) allowed.add(v.toFixed(d));
    for (let d = 0; d <= 1; d++) allowed.add(Math.abs(100 * v).toFixed(d));   // points, CI bounds
  } else if (v && typeof v === "object") Object.values(v).forEach(walk);
})(site);

const text = html
  .replace(/<script[\s\S]*?<\/script>/g, " ")
  .replace(/<style[\s\S]*?<\/style>/g, " ")
  .replace(/<[^>]+>/g, " ")
  .replace(/&[a-z]+;/g, " ");
const tokens = [...text.matchAll(/(?<![\w.])\d+\.\d+%?|(?<![\w.])\d+%/g)].map((m) => m[0]);
const bad = [...new Set(tokens.filter((t) => !allowed.has(t)))];

if (bad.length) {
  console.error(`Numbers on the page that are not in site.json: ${bad.join(", ")}`);
  process.exit(1);
}
console.log(`OK: ${tokens.length} numbers on the story page, all from site.json.`);

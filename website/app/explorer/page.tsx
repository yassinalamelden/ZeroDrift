import type { Metadata } from "next";
import Explorer from "@/components/Explorer";
import { ExplorerPill, Menu } from "@/components/Chrome";
import { site } from "@/lib/data";
import { typeName } from "@/lib/format";

export const metadata: Metadata = { title: "ZeroDrift Explorer: pick a file, see what the model decided" };

const MENU: [string, string][] = [["../#results", "Results"], ["../#drift", "Drift"], ["../#continual", "Continual"], ["../#map", "Map"], ["../#team", "Report"]];

export default function ExplorerPage() {
  return (
    <div className="explorer-page">
      <Menu links={MENU} explorerCurrent />
      <ExplorerPill />
      <main id="main" className="wrap">
        <div className="sec-tag"><span className="tag">Explorer</span><span className="src">{`// ZeroDrift checkpoint · test + challenge rows · ${typeName(site.model.file_type)}`}</span></div>
        <h1 className="h2">Pick a file. See what the model decided.</h1>
        <p className="lede">Filter the sample list, select a row, and read the score against the 1%-FPR threshold. These are real files from the test weeks and the challenge set, scored by the ZeroDrift checkpoint when the site was built.</p>
        <Explorer />
      </main>
      <footer>
        <div className="wrap">
          <div className="safety-box"><span className="label">Safety</span><p>{site.safety}</p></div>
          <p className="meta">ZeroDrift · E-JUST Deep Learning · scores saved from the ZeroDrift checkpoint · every number comes from results/*.csv</p>
        </div>
      </footer>
    </div>
  );
}

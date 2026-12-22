// The story page. Every number comes from public/data/site.json, which scripts/build_site_data.py builds from
// results/*.csv; nothing here is typed by hand.
import Link from "next/link";
import Hero from "@/components/Hero";
import { HomeNav, Menu, Reveals } from "@/components/Chrome";
import { AgeChart, CiChart, CountUp, DriftChart, GrowIn, ResultsTable } from "@/components/Charts";
import MapSection from "@/components/MapSection";
import { site } from "@/lib/data";
import { pct, pts, REPO, REPORT_URL, typeName } from "@/lib/format";

const NET = "Dot_Net";
const MENU: [string, string][] = [["#problem", "Problem"], ["#results", "Results"], ["#drift", "Drift"], ["#continual", "Continual"], ["#map", "Map"], ["#fails", "Where it fails"], ["#team", "Report"]];

function SecTag({ n, name, src }: { n: string; name: string; src: string }) {
  return <div className="sec-tag reveal"><span className="tag">{`${n} · ${name}`}</span><span className="src">{`// ${src}`}</span></div>;
}

export default function Home() {
  const s = site, c = s.continual, h = s.horizon, d = s.drift_cause;
  const challenge = (type: string) => s.results[type].rows.find((r) => r.key === "challenge_detection")!.values;
  const lgbmWinsAll = Object.values(s.results).every((t) => t.rows.every((r) => r.winner === "lgbm"));
  const wins = (type: string) => s.results[type].rows.filter((r) => r.winner === "lgbm").length;
  const facts: [string, string, string][] = [
    [pct(challenge(NET).zerodrift), "Challenge-set malware caught", `Malware no antivirus flagged when first scanned (.NET, ZeroDrift). LightGBM catches ${pct(challenge(NET).lgbm)}.`],
    [`${pct(d.baseline_fpr)} → ${pct(d.shock_fpr)}`, "False alarms after the week-31 shock", "A frozen detector on clean files, before vs after the drift shock (.NET)."],
    [pct(h.worst_block.fpr.zerodrift), "False alarms once a model ages", `Trained on weeks 1-12, tested on weeks ${h.worst_block.test_weeks}: it held up for about three months, then false alarms jumped.`],
  ];
  const buckets = s.challenge?.groups.filter((g) => g.grouping === "av_group" || (g.grouping === "signature" && g.group === "signed")) ?? [];
  const ci = (x: { ci_low: number; ci_high: number }) => `${(100 * x.ci_low).toFixed(1)} to ${(100 * x.ci_high).toFixed(1)}`;

  return (
    <>
      <Menu links={MENU} />
      <HomeNav />
      <Reveals />
      <main id="main">
        <Hero weekly={s.weekly[NET]} files={s.hero} typeLabel={typeName(NET)} />

        <div className="wrap">
          <div className="stats">
            <div className="card stat reveal"><div className="label">TPR at 1% FPR · continual vs frozen</div>
              <CountUp className="num g" text={`${pts(c.headline.diff)} pts`} />
              <p>{`95% CI ${ci(c.headline)}, weeks 33-64. Updating on a random 2.5% slice per 4-week block.`}</p></div>
            <div className="card stat reveal"><div className="label">False alarms · frozen → updated</div>
              <CountUp className="num" text={`${pct(c.frozen.fpr)} → ${pct(c.updated.fpr)}`} />
              <p>{`Most of the drop is recalibration: re-setting the threshold alone gives ${pct(c.threshold_only.fpr)}.`}</p></div>
            <div className="card stat reveal"><div className="label">vs LightGBM · test weeks 53-64</div><div className="num o">LightGBM leads</div>
              <p>{lgbmWinsAll ? "ZeroDrift does not beat it on any of the four metrics in either file type." : "LightGBM wins most rows; see the results table."}</p></div>
          </div>
        </div>

        <section className="section" id="problem" aria-labelledby="problem-title">
          <div className="wrap">
            <SecTag n="02" name="The problem" src={s.sources.problem} />
            <h2 className="h2 reveal" id="problem-title">Malware changes. A frozen model does not.</h2>
            <p className="lede reveal">Two things break a detector over time: new malware nobody flagged yet, and the clean software around it shifting under the model. We measure both.</p>
            <div className="facts">
              {facts.map(([big, title, p], i) => (
                <div className="fact reveal" key={title}><span className="n">{`.0${i + 1}`}</span><CountUp className="big" text={big} /><div><h3>{title}</h3><p>{p}</p></div></div>
              ))}
            </div>
          </div>
        </section>

        <section className="section" id="results" aria-labelledby="results-title">
          <div className="wrap">
            <SecTag n="03" name="Results" src={s.sources.results} />
            <h2 className="h2 reveal" id="results-title">LightGBM wins the table. We report it anyway.</h2>
            <p className="lede reveal">Test weeks 53-64 on EMBER2024. ZeroDrift is a residual MLP on the same pre-extracted features. The best value in each row is bold.</p>
            <div className="grid-2">
              <ResultsTable results={s.results} />
              <aside className="card howto reveal" aria-label="How to read this">
                <div className="label" style={{ marginBottom: 16 }}>How to read this</div>
                <p className="lead">{`Bold = best value in the row. LightGBM takes ${wins(NET)} of 4 rows in .NET, and ${wins("Win64")} of 4 in Win64.`}</p>
                <p>Main results are one seed. Differences of a point or two are inside seed noise. ZD = ZeroDrift, LGBM = LightGBM.</p>
                <p>{`lgbm_official (EMBER2024's tuned settings) is only a footnote: .NET TPR at 1% FPR ${pct(s.results[NET].lgbm_official_tpr_at_1fpr, 2)}.`}</p>
              </aside>
            </div>
          </div>
        </section>

        <section className="section" id="drift" aria-labelledby="drift-title">
          <div className="wrap">
            <SecTag n="04" name="Drift over time" src={s.sources.drift} />
            <h2 className="h2 reveal" id="drift-title">{`Both models dip at week ${s.weekly[NET].dip_week}.`}</h2>
            <p className="lede reveal">Weekly TPR at 1% FPR on the test weeks. LightGBM stays ahead nearly every week; neither one is immune to drift.</p>
            <DriftChart weekly={s.weekly} />
          </div>
        </section>

        <section className="section" id="ageing" aria-labelledby="ageing-title">
          <div className="wrap">
            <SecTag n="05" name="How models age" src={s.sources.horizon} />
            <h2 className="h2 reveal" id="ageing-title">Train once, and the clock starts.</h2>
            <p className="lede reveal">{`Both models trained on weeks 1-12 and tested on later 12-week blocks. By weeks ${h.worst_block.test_weeks} they raise ${pct(h.worst_block.fpr.zerodrift)} (ZeroDrift) and ${pct(h.worst_block.fpr.lgbm)} (LightGBM) false alarms instead of 1%. Retraining on recent weeks (37-48) brings that back down.`}</p>
            <div className="grid-2">
              <AgeChart old={h.old} />
              <div className="stack">
                <div className="card stat reveal"><div className="label">{`False alarms · weeks ${h.worst_block.test_weeks}`}</div>
                  <CountUp className="num r" text={pct(h.worst_block.fpr.zerodrift)} />
                  <p>{`ZeroDrift trained on weeks 1-12 (LightGBM: ${pct(h.worst_block.fpr.lgbm)}). Both models hold up for about three months, then false alarms jump.`}</p></div>
                <div className="card stat reveal"><div className="label">{`False alarms · weeks ${h.retrain.test_weeks}`}</div>
                  <CountUp className="num g" text={`${pct(h.retrain.fpr_before.zerodrift)} → ${pct(h.retrain.fpr_after.zerodrift)}`} />
                  <p>{`ZeroDrift trained on weeks 1-12, then on recent weeks 37-48. LightGBM: ${pct(h.retrain.fpr_before.lgbm)} → ${pct(h.retrain.fpr_after.lgbm)}.`}</p></div>
              </div>
            </div>
          </div>
        </section>

        <section className="section" id="continual" aria-labelledby="continual-title">
          <div className="wrap">
            <SecTag n="06" name="Continual learning · headline" src={s.sources.continual} />
            <h2 className="h2 reveal" id="continual-title">Update on 2.5% of the labels and most of the damage is repaired.</h2>
            <p className="lede reveal">After the week-31 drift shock, we let ZeroDrift update on a random 2.5% slice of each 4-week block and scored weeks 33-64 against the same model left frozen. This is the result we would defend.</p>
            <div className="ba">
              <div className="card reveal"><div className="label">Before · frozen</div><h3>Frozen detector</h3><p className="sub">Weights fixed after training. Weeks 33-64.</p>
                <div className="pair"><div><div className="label">TPR at 1% FPR</div><CountUp className="v" text={pct(c.frozen.tpr_at_1fpr)} /></div>
                  <div><div className="label">False alarms</div><CountUp className="v" text={pct(c.frozen.fpr)} /></div></div></div>
              <div className="card after reveal"><div className="label">After · updated</div><h3>Updated on a 2.5% random slice</h3>
                <p className="sub">{`About ${Math.round(c.updated.labels / 1000)},000 labels per run, ${c.updated.seeds} seeds. Weeks 33-64.`}</p>
                <div className="pair"><div><div className="label">TPR at 1% FPR</div><CountUp className="v" text={pct(c.updated.tpr_at_1fpr)} /></div>
                  <div><div className="label">False alarms</div><CountUp className="v" text={pct(c.updated.fpr)} /></div></div></div>
            </div>
            <div className="callout reveal" role="note"><div className="label">Read this before quoting the false-alarm drop</div>
              <p>{`Most of the false-alarm drop is recalibration. Re-setting the threshold on recent data, with no new weights, already takes false alarms from ${pct(c.frozen.fpr)} to ${pct(c.threshold_only.fpr)}. The model updates add the detection gain: ${pts(c.headline.diff)} pts TPR at 1% FPR (95% CI ${ci(c.headline)}, Holm-adjusted p = ${(c.headline.p_holm ?? 0).toFixed(3)}).`}</p></div>
            <CiChart bars={c.bars} shuffled={c.shuffled} />
          </div>
        </section>

        <section className="section" id="map" aria-labelledby="map-title">
          <div className="wrap">
            <SecTag n="07" name="Embedding map" src={s.sources.map} />
            <h2 className="h2 reveal" id="map-title">Where the model puts files, and where it gets lost.</h2>
            <MapSection />
          </div>
        </section>

        <section className="section" id="fails" aria-labelledby="fails-title">
          <div className="wrap">
            <SecTag n="08" name="Where it fails" src={s.sources.fails} />
            <h2 className="h2 reveal" id="fails-title">The hard cases, and what we could and could not explain.</h2>
            <p className="lede reveal">Challenge malware is the weak spot, most of all on Win64. The drift-cause study found a lead, not a proof.</p>
            <div className="grid-2 g-fails">
              <div className="card reveal">
                <div className="label">Challenge-set detection · at the 1%-FPR threshold</div>
                <GrowIn>
                  {Object.keys(s.results).map((type) => (
                    <div key={type}>
                      <div className="ft-name">{typeName(type)}</div>
                      {(["zerodrift", "lgbm"] as const).map((m) => (
                        <div className="hbar" key={m}><span>{m === "zerodrift" ? "ZeroDrift" : "LightGBM"}</span>
                          <div className="track"><div className="fill" style={{ width: `${100 * challenge(type)[m]}%`, background: m === "zerodrift" ? "var(--series-zd)" : "var(--lgbm)" }} /></div>
                          <b style={{ color: m === "zerodrift" ? "var(--series-zd)" : "var(--lgbm)" }}>{pct(challenge(type)[m])}</b></div>
                      ))}
                    </div>
                  ))}
                </GrowIn>
                <div className="buckets">
                  <div className="label" style={{ marginBottom: 10 }}>.NET challenge buckets · from results/error_analysis/</div>
                  <div className="bucket muted"><span>Bucket (files)</span>
                    <span><span className="long">ZeroDrift</span><span className="short">ZD</span></span><span><span className="long">LightGBM</span><span className="short">LGBM</span></span></div>
                  {buckets.map((g) => (
                    <div className="bucket" key={g.group}>
                      <span>{`${g.group === "signed" ? "digitally signed" : `antivirus today: ${g.group}`} (${g.files})`}</span>
                      <span style={g.detected_zerodrift >= g.detected_lgbm ? { fontWeight: 700 } : undefined}>{pct(g.detected_zerodrift)}</span>
                      <span style={{ color: "var(--lgbm)", fontWeight: g.detected_lgbm >= g.detected_zerodrift ? 700 : undefined }}>{pct(g.detected_lgbm)}</span>
                    </div>
                  ))}
                </div>
              </div>
              <div className="card cause reveal">
                <div className="label">{`Drift cause · false-alarm jump ${pct(d.baseline_fpr)} → ${pct(d.shock_fpr)}`}</div>
                <CountUp className="big" text={pct(d.fraction_removed)} />
                <p>{`of the jump disappears when ${d.k === 5 ? "five" : d.k} import columns are neutralised. ${pct(1 - d.fraction_removed)} stays unexplained.`}</p>
                <div className="meter" role="img" aria-label={`${pct(d.fraction_removed)} of the jump explained`}><span style={{ width: `${100 * d.fraction_removed}%` }} /></div>
                <small>{`A lead, not a proof: the column group and k were chosen on the same weeks, and it beats ${d.controls_beaten} of ${d.controls} random controls (empirical p = ${d.empirical_p.toFixed(3)}, the smallest ${d.controls} controls allow).`}</small>
              </div>
            </div>
          </div>
        </section>

        <section className="section" id="team" aria-labelledby="team-title">
          <div className="wrap">
            <div className="sec-tag reveal"><span className="tag">09 · Team + links</span><span className="src">{"// github.com/yassinalamelden/ZeroDrift"}</span></div>
            <h2 className="h2 reveal" id="team-title">Three people, one course project.</h2>
            <p className="lede reveal">E-JUST Deep Learning. Everything on this site is generated from the CSVs in the repository.</p>
            <div className="team">
              <div className="card reveal"><div className="ini">YM</div><h3>Yassin Mahmoud Alam Elden</h3><div className="role">Lead · main model</div><p>Residual-MLP detector and the EMBER2024 training pipeline.</p></div>
              <div className="card reveal"><div className="ini">NA</div><h3>Nour Atef</h3><div className="role">Baseline · robustness · continual</div><p>LightGBM baseline, drift study and the continual-learning experiments.</p></div>
              <div className="card reveal"><div className="ini">MF</div><h3>Moamen Fouad</h3><div className="role">Data · evaluation · demo</div><p>Data pipeline, evaluation, and this website.</p></div>
            </div>
            <nav className="links reveal" aria-label="Project links">
              <a href={REPORT_URL} rel="noopener">Report (PDF)<span>report/ZeroDrift_Report.pdf</span><em aria-hidden="true">↗</em></a>
              <a href={REPO} rel="noopener">Source code<span>github.com/yassinalamelden/ZeroDrift</span><em aria-hidden="true">↗</em></a>
              <a href="https://github.com/FutureComputing4AI/EMBER2024" rel="noopener">Dataset<span>EMBER2024 (thrember), pre-extracted feature vectors</span><em aria-hidden="true">↗</em></a>
              <Link href="/explorer/">Explorer<span>pick a real file: the model&apos;s verdict and its 128-d nearest neighbours</span><em aria-hidden="true">›</em></Link>
            </nav>
          </div>
        </section>
      </main>

      <footer>
        <div className="wrap">
          <div className="safety-box"><span className="label">Safety</span><p>{s.safety}</p></div>
          <p className="meta">ZeroDrift · E-JUST Deep Learning · every number comes from results/*.csv · main results are one seed</p>
        </div>
      </footer>
    </>
  );
}

import type { ImageResult } from "../api";
import { percent } from "../format";
import { Caveats, Explanation } from "./Notes";
import ProbabilityBar from "./ProbabilityBar";

export default function ImageResultView({ result, preview }: { result: ImageResult; preview?: string | null }) {
  const ok = result.status === "ok" && result.p_hcc !== null;
  return (
    <div className="result-grid">
      <section className="card verdict">
        {ok ? (
          <>
            <div className="eyebrow">Model result</div>
            <div className={`decision ${result.decision === "HCC" ? "hcc" : "hem"}`}>{result.decision}</div>
            <div className="big-number">
              P(HCC) <strong>{percent(result.p_hcc)}</strong>
            </div>
            <ProbabilityBar value={result.p_hcc!} threshold={result.threshold} />
          </>
        ) : (
          <>
            <div className="eyebrow">Not classified</div>
            <div className="decision warn">Image rejected</div>
            <p>{result.warning}</p>
          </>
        )}
        {preview && <img className="preview" src={preview} alt="Uploaded ultrasound" />}
      </section>
      <div className="stack">
        <Explanation lines={result.explanation} />
        <Caveats lines={result.caveats} />
        <p className="muted small">Model: {result.model}</p>
      </div>
    </div>
  );
}

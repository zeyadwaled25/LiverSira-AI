import type { ReportResult } from "../api";
import HighlightedText from "./HighlightedText";
import { Caveats, Explanation } from "./Notes";

const FIELD_LABELS: Record<string, string> = {
  presence: "Lesion present",
  count: "Lesion count",
  segments: "Segments",
  attenuation: "Attenuation",
  diameter_cm: "Largest diameter",
};

function fieldValue(value: unknown): string {
  if (value === true) return "Yes";
  if (value === false) return "No";
  if (value === null || value === undefined) return "–";
  return String(value);
}

export default function ReportResultView({ result, original }: { result: ReportResult; original: string }) {
  const highlights = result.evidence_spans
    .filter((s) => s.original_start !== null && s.original_end !== null)
    .map((s) => ({ start: s.original_start!, end: s.original_end!, title: "Evidence for the lesion count" }));
  return (
    <div className="result-grid">
      <div className="stack">
        <section className="card verdict">
          <div className="eyebrow">Model result</div>
          <div className={`decision ${result.has_lesion ? "hcc" : "hem"}`}>
            {result.has_lesion ? "Liver lesion present" : "No liver lesion"}
          </div>
          <div className="big-number">
            Count <strong>{result.lesion_count ?? "unknown"}</strong>
          </div>
          {result.needs_review && <div className="pill warn">Needs review by a person</div>}
        </section>
        <section className="card">
          <h3>Fields</h3>
          <table className="fields">
            <tbody>
              {result.fields.map((f) => (
                <tr key={f.field} className={f.status === "not_ready" ? "dim" : ""}>
                  <th>{FIELD_LABELS[f.field] ?? f.field}</th>
                  <td>{f.status === "not_ready" ? "Not available yet" : fieldValue(f.value)}</td>
                  <td className="muted small">
                    {f.status === "not_ready" ? "no validated model" : [f.source, f.score != null ? `score ${f.score.toFixed(2)}` : null].filter(Boolean).join(" · ")}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>
        {result.review_flags.length > 0 && (
          <section className="card">
            <h3>Review flags</h3>
            <ul className="flags">
              {result.review_flags.map((f, i) => (
                <li key={i}>
                  <span className={`pill ${f.severity === "critical" ? "danger" : "warn"}`}>{f.severity}</span> {f.detail}
                </li>
              ))}
            </ul>
          </section>
        )}
      </div>
      <div className="stack">
        <Explanation lines={result.explanation} />
        <section className="card">
          <h3>Report</h3>
          <HighlightedText text={original} highlights={highlights} />
          <details>
            <summary>Liver sentences the models read</summary>
            <p className="report-text muted">{result.liver_text || "(none found)"}</p>
          </details>
        </section>
        <Caveats lines={result.caveats} />
        <p className="muted small">Model: {result.model}</p>
      </div>
    </div>
  );
}

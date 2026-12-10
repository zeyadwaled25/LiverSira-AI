import { percent } from "../format";

// P(HCC) on a 0–100% track with the decision threshold marked.
export default function ProbabilityBar({ value, threshold }: { value: number; threshold: number }) {
  const hcc = value >= threshold;
  return (
    <div className="prob" role="img" aria-label={`P(HCC) ${percent(value)}, threshold ${percent(threshold)}`}>
      <div className="prob-track">
        <div className={`prob-fill ${hcc ? "hcc" : "hem"}`} style={{ width: `${Math.max(value * 100, 1)}%` }} />
        <div className="prob-threshold" style={{ left: `${threshold * 100}%` }}>
          <span>threshold {percent(threshold)}</span>
        </div>
      </div>
      <div className="prob-scale">
        <span>Hemangioma</span>
        <span>HCC</span>
      </div>
    </div>
  );
}

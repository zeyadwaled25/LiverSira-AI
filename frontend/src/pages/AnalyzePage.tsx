import { useRef, useState, type DragEvent, type FormEvent } from "react";
import { useNavigate } from "react-router-dom";
import { api, ApiError } from "../api";

const MAX_MB = 10;
const ACCEPT = ["image/png", "image/jpeg", "image/bmp"];
const SAMPLE_REPORT =
  "FINDINGS: The liver is normal in size with a smooth contour. Two hypoechoic lesions are seen in the right lobe, " +
  "the largest measuring 2.1 cm. The gallbladder is unremarkable. The spleen and both kidneys are normal.\n" +
  "IMPRESSION: Two focal liver lesions; further characterization is recommended.";

export default function AnalyzePage() {
  const navigate = useNavigate();
  const [tab, setTab] = useState<"image" | "report">("image");
  const [label, setLabel] = useState("");
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [text, setText] = useState("");
  const [dragging, setDragging] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const input = useRef<HTMLInputElement>(null);

  function choose(f: File | undefined) {
    setError(null);
    if (!f) return;
    if (!ACCEPT.includes(f.type)) return setError("Choose a PNG, JPEG or BMP image.");
    if (f.size > MAX_MB * 1024 * 1024) return setError(`The image is larger than ${MAX_MB} MB.`);
    setFile(f);
    // The old preview is released here, not on unmount: the result page still shows the current one.
    if (preview) URL.revokeObjectURL(preview);
    setPreview(URL.createObjectURL(f));
  }

  function drop(e: DragEvent) {
    e.preventDefault();
    setDragging(false);
    choose(e.dataTransfer.files[0]);
  }

  async function submit(e: FormEvent) {
    e.preventDefault();
    setError(null);
    setBusy(true);
    try {
      const prediction =
        tab === "image" ? await api.predictImage(file!, label) : await api.analyzeReport(text, label);
      navigate(`/results/${prediction.id}`, { state: { preview: tab === "image" ? preview : null } });
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Something went wrong");
    } finally {
      setBusy(false);
    }
  }

  const ready = tab === "image" ? file !== null : text.trim().length > 0;

  return (
    <div className="narrow">
      <h1>New analysis</h1>
      <p className="muted">Upload a liver ultrasound image or paste a radiology report. The result is saved to your history.</p>

      <div className="tabs" role="tablist">
        <button role="tab" aria-selected={tab === "image"} className={tab === "image" ? "active" : ""} onClick={() => setTab("image")}>
          Ultrasound image
        </button>
        <button role="tab" aria-selected={tab === "report"} className={tab === "report" ? "active" : ""} onClick={() => setTab("report")}>
          Report text
        </button>
      </div>

      <form className="card" onSubmit={submit}>
        <label>
          Patient or case label <span className="muted">(optional, avoid real names)</span>
          <input value={label} onChange={(e) => setLabel(e.target.value)} maxLength={120} placeholder="e.g. Case 12" />
        </label>

        {tab === "image" ? (
          <div
            className={`dropzone ${dragging ? "dragging" : ""}`}
            onDragOver={(e) => {
              e.preventDefault();
              setDragging(true);
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={drop}
            onClick={() => input.current?.click()}
            role="button"
            tabIndex={0}
            onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && input.current?.click()}
          >
            <input ref={input} type="file" accept={ACCEPT.join(",")} hidden onChange={(e) => choose(e.target.files?.[0])} />
            {preview ? (
              <>
                <img src={preview} alt="Selected ultrasound" />
                <span className="muted small">{file?.name} · click to change</span>
              </>
            ) : (
              <>
                <strong>Drop a B-mode ultrasound image here</strong>
                <span className="muted small">or click to choose · PNG, JPEG or BMP · up to {MAX_MB} MB</span>
              </>
            )}
          </div>
        ) : (
          <label>
            <span className="row-between">
              Report text
              <button type="button" className="btn link small" onClick={() => setText(SAMPLE_REPORT)}>
                Use a sample report
              </button>
            </span>
            <textarea value={text} onChange={(e) => setText(e.target.value)} rows={10} maxLength={20000} placeholder="Paste the findings and impression…" />
            <span className="hint">{text.length.toLocaleString()} / 20,000 characters</span>
          </label>
        )}

        {error && (
          <div className="alert" role="alert">
            {error}
          </div>
        )}
        <button className="btn primary" disabled={!ready || busy}>
          {busy ? "Analyzing…" : "Analyze"}
        </button>
      </form>
    </div>
  );
}

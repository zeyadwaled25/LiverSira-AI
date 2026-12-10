import { useEffect, useState } from "react";
import { Link, useLocation, useNavigate, useParams } from "react-router-dom";
import { api, ApiError, type Prediction } from "../api";
import ImageResultView from "../components/ImageResultView";
import ReportResultView from "../components/ReportResultView";
import { dateTime } from "../format";

export default function ResultPage() {
  const { id } = useParams();
  const location = useLocation();
  const navigate = useNavigate();
  const preview = (location.state as { preview?: string | null } | null)?.preview ?? null;
  const [prediction, setPrediction] = useState<Prediction | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api
      .get(Number(id))
      .then(setPrediction)
      .catch((e) => setError(e instanceof ApiError ? e.message : "Could not load the result"));
  }, [id]);

  async function remove() {
    if (!prediction || !window.confirm("Delete this result from your history?")) return;
    await api.remove(prediction.id);
    navigate("/history");
  }

  if (error) return <div className="alert">{error}</div>;
  if (!prediction) return <div className="center muted">Loading…</div>;

  return (
    <div>
      <div className="row-between page-head">
        <div>
          <Link to="/history" className="muted small">
            ← History
          </Link>
          <h1>{prediction.patient_label || (prediction.kind === "image" ? prediction.input_name : "Report analysis")}</h1>
          <p className="muted">
            {prediction.kind === "image" ? "Ultrasound image" : "Report text"} · {dateTime(prediction.created_at)}
          </p>
        </div>
        <div className="actions">
          <Link to="/" className="btn">
            New analysis
          </Link>
          <button className="btn danger-ghost" onClick={remove}>
            Delete
          </button>
        </div>
      </div>
      {prediction.kind === "image" ? (
        <ImageResultView result={prediction.result} preview={preview} />
      ) : (
        <ReportResultView result={prediction.result} original={prediction.input_text} />
      )}
    </div>
  );
}

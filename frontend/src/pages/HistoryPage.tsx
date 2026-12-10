import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { api, ApiError, type PredictionPage } from "../api";
import { dateTime } from "../format";

const PAGE = 10;

export default function HistoryPage() {
  const [kind, setKind] = useState("");
  const [query, setQuery] = useState("");
  const [search, setSearch] = useState("");
  const [offset, setOffset] = useState(0);
  const [page, setPage] = useState<PredictionPage | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const t = setTimeout(() => {
      setSearch(query);
      setOffset(0);
    }, 300);
    return () => clearTimeout(t);
  }, [query]);

  useEffect(() => {
    api
      .list({ kind, q: search, limit: PAGE, offset })
      .then((p) => {
        setPage(p);
        setError(null);
      })
      .catch((e) => setError(e instanceof ApiError ? e.message : "Could not load the history"));
  }, [kind, search, offset]);

  return (
    <div>
      <div className="row-between page-head">
        <h1>History</h1>
        <Link to="/" className="btn primary">
          New analysis
        </Link>
      </div>
      <div className="filters">
        <input placeholder="Search by label…" value={query} onChange={(e) => setQuery(e.target.value)} aria-label="Search by label" />
        <select
          value={kind}
          onChange={(e) => {
            setKind(e.target.value);
            setOffset(0);
          }}
          aria-label="Type"
        >
          <option value="">All types</option>
          <option value="image">Images</option>
          <option value="report">Reports</option>
        </select>
      </div>
      {error && <div className="alert">{error}</div>}
      {page && page.items.length === 0 && (
        <div className="card empty">
          <p>No results yet.</p>
          <Link to="/" className="btn primary">
            Run your first analysis
          </Link>
        </div>
      )}
      {page && page.items.length > 0 && (
        <>
          <ul className="history">
            {page.items.map((p) => (
              <li key={p.id}>
                <Link to={`/results/${p.id}`} className="card history-item">
                  <span className={`kind ${p.kind}`}>{p.kind === "image" ? "Image" : "Report"}</span>
                  <span className="history-main">
                    <strong>{p.patient_label || p.input_name || "Untitled"}</strong>
                    <span className="muted small">{dateTime(p.created_at)}</span>
                  </span>
                  <span className="history-summary">{p.summary}</span>
                  {p.needs_review && <span className="pill warn">review</span>}
                </Link>
              </li>
            ))}
          </ul>
          <div className="pager">
            <button className="btn small" disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - PAGE))}>
              Previous
            </button>
            <span className="muted small">
              {offset + 1}–{offset + page.items.length} of {page.total}
            </span>
            <button className="btn small" disabled={offset + PAGE >= page.total} onClick={() => setOffset(offset + PAGE)}>
              Next
            </button>
          </div>
        </>
      )}
    </div>
  );
}

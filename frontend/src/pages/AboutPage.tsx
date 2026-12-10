import { useEffect, useState } from "react";
import { api, type ModelInfo } from "../api";

export default function AboutPage() {
  const [models, setModels] = useState<ModelInfo[] | null>(null);
  useEffect(() => {
    api.models().then(setModels).catch(() => setModels([]));
  }, []);
  return (
    <div className="narrow">
      <h1>The models</h1>
      <p className="muted">Both models are frozen research models. A model loads the first time it is used.</p>
      {models?.map((m) => (
        <section className="card" key={m.name}>
          <div className="row-between">
            <h3>{m.task}</h3>
            <span className={`pill ${m.available ? (m.loaded ? "ok" : "") : "danger"}`}>
              {m.available ? (m.loaded ? "loaded" : "ready") : "unavailable"}
            </span>
          </div>
          <p className="muted small">{m.name}</p>
          <p>Input: {m.input}</p>
          {m.detail && <p className="alert small">{m.detail}</p>}
        </section>
      ))}
      <section className="card caveats">
        <h3>Why there is no heat map</h3>
        <p>
          Grad-CAM maps were computed during development, but their weight falls on the edges of the ultrasound fan, not on
          the lesion. Showing them would suggest an explanation the model does not have, so results are explained with the
          calibrated probability, the threshold and the text evidence instead.
        </p>
      </section>
    </div>
  );
}

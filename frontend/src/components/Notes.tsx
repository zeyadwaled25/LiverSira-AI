export function Explanation({ lines }: { lines: string[] }) {
  return (
    <section className="card">
      <h3>Why this result</h3>
      <ul className="explain">
        {lines.map((line, i) => (
          <li key={i}>{line}</li>
        ))}
      </ul>
    </section>
  );
}

export function Caveats({ lines }: { lines: string[] }) {
  return (
    <section className="card caveats">
      <h3>Limits of this model</h3>
      <ul>
        {lines.map((line, i) => (
          <li key={i}>{line}</li>
        ))}
      </ul>
    </section>
  );
}

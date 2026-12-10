import type { ReactNode } from "react";

export interface Highlight {
  start: number;
  end: number;
  title?: string;
}

// Renders text with <mark> around the given character ranges (overlaps are skipped).
export default function HighlightedText({ text, highlights }: { text: string; highlights: Highlight[] }) {
  const sorted = [...highlights].filter((h) => h.end > h.start && h.end <= text.length).sort((a, b) => a.start - b.start);
  const parts: ReactNode[] = [];
  let cursor = 0;
  sorted.forEach((h, i) => {
    if (h.start < cursor) return;
    parts.push(text.slice(cursor, h.start));
    parts.push(
      <mark key={i} title={h.title}>
        {text.slice(h.start, h.end)}
      </mark>,
    );
    cursor = h.end;
  });
  parts.push(text.slice(cursor));
  return <p className="report-text">{parts}</p>;
}

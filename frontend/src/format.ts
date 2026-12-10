export function percent(p: number | null | undefined): string {
  if (p === null || p === undefined) return "–";
  if (p < 0.01) return "<1%";
  if (p > 0.99) return ">99%";
  return `${Math.round(p * 100)}%`;
}

export function dateTime(iso: string): string {
  // The API stores UTC; SQLite drops the zone, so treat a bare timestamp as UTC.
  const value = /[zZ]|[+-]\d\d:?\d\d$/.test(iso) ? iso : `${iso}Z`;
  return new Date(value).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
}

// Typed client for the LiverSira AI API.

const BASE = (import.meta.env.VITE_API_URL ?? "").replace(/\/$/, "");
const TOKEN_KEY = "liversira.token";

export interface User {
  id: number;
  email: string;
  full_name: string;
  created_at: string;
}

export interface TokenResponse {
  access_token: string;
  token_type: "bearer";
  expires_in: number;
  user: User;
}

export interface ImageResult {
  status: "ok" | "rejected";
  decision: "HCC" | "Hemangioma" | null;
  p_hcc: number | null;
  threshold: number;
  colored_fraction: number;
  warning: string | null;
  note: string;
  explanation: string[];
  caveats: string[];
  model: string;
}

export interface FieldResult {
  field: "presence" | "count" | "segments" | "attenuation" | "diameter_cm";
  status: "extracted" | "abstained" | "not_ready";
  system?: string | null;
  source?: string | null;
  value?: string | number | boolean | number[] | null;
  score?: number | null;
  reason?: string | null;
}

export interface EvidenceSpan {
  target_field: string;
  text: string;
  start: number;
  end: number;
  original_start: number | null;
  original_end: number | null;
}

export interface ReviewFlag {
  code: string;
  detail: string;
  severity: "critical" | "review" | "info";
}

export interface ReportResult {
  status: "ok";
  liver_text: string;
  liver_described: boolean | null;
  has_lesion: boolean;
  presence_score: number | null;
  lesion_count: string | null;
  count_reason: string | null;
  count_source: string | null;
  fields: FieldResult[];
  evidence_spans: EvidenceSpan[];
  review_flags: ReviewFlag[];
  needs_review: boolean;
  explanation: string[];
  caveats: string[];
  model: string;
}

export interface PredictionSummary {
  id: number;
  kind: "image" | "report";
  patient_label: string | null;
  status: string;
  summary: string;
  score: number | null;
  needs_review: boolean;
  input_name: string | null;
  created_at: string;
}

export type Prediction =
  | (PredictionSummary & { kind: "image"; input_text: null; result: ImageResult })
  | (PredictionSummary & { kind: "report"; input_text: string; result: ReportResult });

export interface PredictionPage {
  items: PredictionSummary[];
  total: number;
  limit: number;
  offset: number;
}

export interface ModelInfo {
  name: string;
  task: string;
  input: string;
  loaded: boolean;
  available: boolean;
  detail: string | null;
}

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

export const tokenStore = {
  get: () => localStorage.getItem(TOKEN_KEY),
  set: (token: string) => localStorage.setItem(TOKEN_KEY, token),
  clear: () => localStorage.removeItem(TOKEN_KEY),
};

let onUnauthorized: () => void = () => {};
export function setUnauthorizedHandler(handler: () => void) {
  onUnauthorized = handler;
}

function errorMessage(status: number, body: unknown): string {
  const detail = (body as { detail?: unknown } | null)?.detail;
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) {
    // FastAPI validation errors: [{loc: [...], msg: "..."}]
    return detail
      .map((d: { loc?: (string | number)[]; msg?: string }) => {
        const field = d.loc?.filter((p) => p !== "body").join(".");
        const msg = (d.msg ?? "invalid").replace(/^Value error, /, "");
        return field ? `${field}: ${msg}` : msg;
      })
      .join("; ");
  }
  if (status === 0) return "Cannot reach the server. Is the API running?";
  return `Request failed (${status})`;
}

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers = new Headers(init.headers);
  const token = tokenStore.get();
  if (token) headers.set("Authorization", `Bearer ${token}`);
  if (init.body && !(init.body instanceof FormData)) headers.set("Content-Type", "application/json");
  let response: Response;
  try {
    response = await fetch(`${BASE}${path}`, { ...init, headers });
  } catch {
    throw new ApiError(0, errorMessage(0, null));
  }
  if (response.status === 204) return undefined as T;
  const body = await response.json().catch(() => null);
  if (!response.ok) {
    if (response.status === 401 && token) onUnauthorized();
    throw new ApiError(response.status, errorMessage(response.status, body));
  }
  return body as T;
}

export const api = {
  register: (email: string, full_name: string, password: string) =>
    request<TokenResponse>("/api/auth/register", { method: "POST", body: JSON.stringify({ email, full_name, password }) }),
  login: (email: string, password: string) =>
    request<TokenResponse>("/api/auth/login", { method: "POST", body: JSON.stringify({ email, password }) }),
  me: () => request<User>("/api/auth/me"),
  models: () => request<ModelInfo[]>("/api/models"),
  predictImage: (file: File, patientLabel: string) => {
    const form = new FormData();
    form.append("file", file);
    if (patientLabel.trim()) form.append("patient_label", patientLabel.trim());
    return request<Prediction>("/api/predictions/image", { method: "POST", body: form });
  },
  analyzeReport: (text: string, patientLabel: string) =>
    request<Prediction>("/api/predictions/report", {
      method: "POST",
      body: JSON.stringify({ text, patient_label: patientLabel.trim() || null }),
    }),
  list: (params: { kind?: string; q?: string; limit?: number; offset?: number }) => {
    const query = new URLSearchParams();
    Object.entries(params).forEach(([k, v]) => v !== undefined && v !== "" && query.set(k, String(v)));
    return request<PredictionPage>(`/api/predictions?${query}`);
  },
  get: (id: number) => request<Prediction>(`/api/predictions/${id}`),
  remove: (id: number) => request<void>(`/api/predictions/${id}`, { method: "DELETE" }),
};

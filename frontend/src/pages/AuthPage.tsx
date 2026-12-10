import { useState, type FormEvent } from "react";
import { Link, Navigate, useLocation, useNavigate } from "react-router-dom";
import { api, ApiError } from "../api";
import { useAuth } from "../auth";
import Logo from "../components/Logo";

export default function AuthPage({ mode }: { mode: "login" | "signup" }) {
  const { user, signIn } = useAuth();
  const navigate = useNavigate();
  const location = useLocation();
  const [email, setEmail] = useState("");
  const [name, setName] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const signup = mode === "signup";
  const from = (location.state as { from?: string } | null)?.from ?? "/";

  if (user) return <Navigate to={from} replace />;

  async function submit(event: FormEvent) {
    event.preventDefault();
    setError(null);
    if (signup && (password.length < 8 || !/[A-Za-z]/.test(password) || !/\d/.test(password))) {
      setError("Use at least 8 characters, with a letter and a digit.");
      return;
    }
    setBusy(true);
    try {
      const response = signup ? await api.register(email, name, password) : await api.login(email, password);
      signIn(response);
      navigate(from, { replace: true });
    } catch (e) {
      setError(e instanceof ApiError ? e.message : "Something went wrong");
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="auth">
      <div className="auth-side">
        <Logo size={44} />
        <h1>LiverSira AI</h1>
        <p>Liver ultrasound image classification and radiology report reading, with every result explained and kept in your history.</p>
        <ul>
          <li>HCC vs Hemangioma from one B-mode image</li>
          <li>Lesion presence and count from report text</li>
          <li>Evidence and limits shown with every result</li>
        </ul>
      </div>
      <form className="card auth-form" onSubmit={submit} noValidate>
        <h2>{signup ? "Create an account" : "Sign in"}</h2>
        {signup && (
          <label>
            Full name
            <input value={name} onChange={(e) => setName(e.target.value)} required autoComplete="name" maxLength={120} />
          </label>
        )}
        <label>
          E-mail
          <input type="email" value={email} onChange={(e) => setEmail(e.target.value)} required autoComplete="email" />
        </label>
        <label>
          Password
          <input
            type="password"
            value={password}
            onChange={(e) => setPassword(e.target.value)}
            required
            autoComplete={signup ? "new-password" : "current-password"}
          />
          {signup && <span className="hint">At least 8 characters, with a letter and a digit.</span>}
        </label>
        {error && (
          <div className="alert" role="alert">
            {error}
          </div>
        )}
        <button className="btn primary" disabled={busy}>
          {busy ? "Please wait…" : signup ? "Create account" : "Sign in"}
        </button>
        <p className="muted small center">
          {signup ? (
            <>
              Already have an account? <Link to="/login">Sign in</Link>
            </>
          ) : (
            <>
              New here? <Link to="/signup">Create an account</Link>
            </>
          )}
        </p>
      </form>
    </div>
  );
}

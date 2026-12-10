import { NavLink, Outlet } from "react-router-dom";
import { useAuth } from "../auth";
import Logo from "./Logo";

export default function Layout() {
  const { user, signOut } = useAuth();
  return (
    <div className="shell">
      <header className="topbar">
        <NavLink to="/" className="brand">
          <Logo />
          <span>
            LiverSira <strong>AI</strong>
          </span>
        </NavLink>
        <nav className="nav">
          <NavLink to="/" end>
            New analysis
          </NavLink>
          <NavLink to="/history">History</NavLink>
          <NavLink to="/about">Models</NavLink>
        </nav>
        <div className="account">
          <span className="muted hide-sm">{user?.full_name}</span>
          <button className="btn ghost small" onClick={signOut}>
            Sign out
          </button>
        </div>
      </header>
      <main className="content">
        <Outlet />
      </main>
      <footer className="footer">
        Research prototype for a graduation project. Not a medical device; not for diagnosis or treatment.
      </footer>
    </div>
  );
}

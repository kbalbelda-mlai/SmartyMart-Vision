import { useEffect, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import LoginModal from '../components/LoginModal.jsx';
import { RuntimeChip } from '../components/TopBar.jsx';
import { api } from '../api.js';

function PlaceholderIcon({ file, label = 'IMG' }) {
  const [loaded, setLoaded] = useState(false);
  return (
    <span className={`placeholder-icon ${loaded ? 'icon-loaded' : ''}`} aria-hidden="true">
      <img className="icon-img" src={`/assets/icons/${file}`} alt="" onLoad={() => setLoaded(true)} onError={(event) => { setLoaded(false); event.currentTarget.style.display = 'none'; }} />
      {!loaded && <span>{label}</span>}
    </span>
  );
}

export default function LandingPage() {
  const [login, setLogin] = useState(false);
  const [runtime, setRuntime] = useState(null);
  const [cashierLogin, setCashierLogin] = useState(false);
  const [cashier, setCashier] = useState(() => {
    try { return JSON.parse(localStorage.getItem('smartymart_cashier_user') || 'null'); } catch { return null; }
  });
  const navigate = useNavigate();

  useEffect(() => {
    let stopped = false;
    async function loadRuntime() {
      try {
        const info = await api.runtimeInfo();
        if (!stopped) setRuntime(info);
      } catch {
        if (!stopped) setRuntime(null);
      }
    }
    loadRuntime();
    const id = window.setInterval(loadRuntime, 15000);
    return () => { stopped = true; window.clearInterval(id); };
  }, []);

  return (
    <main className="landing-page refined-landing">
      <div className="landing-band">
        <RuntimeChip runtime={runtime} className="landing-runtime-chip" />
      </div>
      <section className="landing-content">
        <div className="landing-copy">
          <p className="welcome">Welcome to</p>
          <h1><span>SMARTYMART</span><em>Vision</em></h1>
          <p className="tagline witty-copy">
            Meet your camera-powered grocery counter: scan the item, let the system recognize it,
            and watch the cart build itself. SmartyMart-Vision is a small-store POS prototype that
            blends computer vision, item management, model updates, and sales tracking into one tidy checkout flow.
          </p>

          <div className="cashier-status-card">
            <span>Current User</span>
            <b>{cashier?.username || 'None'}</b>
            {cashier && <button type="button" className="small secondary" onClick={() => { localStorage.removeItem('smartymart_cashier_user'); localStorage.removeItem('smartymart_cashier_token'); setCashier(null); }}>Log out user</button>}
          </div>

          <div className="landing-buttons">
            <button onClick={() => cashier ? navigate('/customer') : setCashierLogin(true)} title={cashier ? 'Start customer transaction' : 'Log in a non-Admin user first'}>
              <PlaceholderIcon file={cashier ? "new_transaction.png" : "user_login.png"} />
              <span>{cashier ? 'New Transaction' : 'User Login Required'}</span>
            </button>
            <button onClick={() => setLogin(true)}>
              <PlaceholderIcon file="admin.png" />
              <span>Admin</span>
            </button>
          </div>
          <p className="creator-watermark">Created by: Kenneth Albelda</p>
        </div>

        <div className="hero-graphic-card">
          <div className="graphic-placeholder rounded-square-placeholder hero-logo-card">
            <img src="/assets/icons/smartymartvision-icon.png" alt="SmartyMart-Vision icon" className="hero-logo-img" />
          </div>
        </div>
      </section>

      {login && <LoginModal onClose={() => setLogin(false)} onSuccess={() => navigate('/admin')} />}
      {cashierLogin && (
        <LoginModal
          mode="cashier"
          title="User Login"
          kicker="Customer Access"
          submitLabel="Set User"
          onClose={() => setCashierLogin(false)}
          onSuccess={(result) => {
            const nextCashier = { username: result.username, role: result.role, user_id: result.user_id || null };
            setCashier(nextCashier);
            setCashierLogin(false);
          }}
        />
      )}
    </main>
  );
}

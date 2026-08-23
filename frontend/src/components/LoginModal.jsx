import { useState } from 'react';
import { api } from '../api.js';

export default function LoginModal({ onClose, onSuccess, mode = 'admin', title = 'Admin Login', kicker = 'Restricted Access', submitLabel = 'Login' }) {
  const [username, setUsername] = useState('');
  const [password, setPassword] = useState('');
  const [msg, setMsg] = useState('');
  const [busy, setBusy] = useState(false);

  async function submit(event) {
    event.preventDefault();
    setMsg('');
    setBusy(true);
    try {
      const result = await api.login({ username: username.trim(), password: password.trim() });
      if (mode === 'cashier') {
        if (String(result.username || '').trim().toLowerCase() === 'admin') {
          setMsg('The hard-coded Admin account cannot be used as the cashier/user for transactions. Please use a non-Admin user account.');
          return;
        }
        localStorage.setItem('smartymart_cashier_token', result.token);
        localStorage.setItem('smartymart_cashier_user', JSON.stringify({ username: result.username, role: result.role, user_id: result.user_id || null }));
      } else {
        localStorage.setItem('smartymart_token', result.token);
        localStorage.setItem('smartymart_user', JSON.stringify({ username: result.username, role: result.role }));
      }
      onSuccess?.(result);
    } catch (error) {
      setMsg(error.message === 'Invalid username or password' ? 'Login failed. Record does not exist or password is incorrect.' : error.message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="modal-backdrop">
      <form className="modal login-modal refined-login" onSubmit={submit}>
        <div className="modal-heading">
          <p>{kicker}</p>
          <h2>{title}</h2>
        </div>

        <label>
          Username
          <input value={username} onChange={(e) => setUsername(e.target.value)} placeholder="Username" autoComplete="username" />
        </label>

        <label>
          Password
          <input
            className="no-password-reveal"
            type="password"
            value={password}
            onChange={(e) => setPassword(e.target.value)}
            placeholder="Password"
            autoComplete="current-password"
            spellCheck="false"
          />
        </label>

        {msg && <p className="error">{msg}</p>}

        <div className="modal-actions">
          <button type="button" className="secondary" onClick={onClose}>Cancel</button>
          <button type="submit" disabled={busy || !username || !password}>{busy ? 'Checking...' : submitLabel}</button>
        </div>
      </form>
    </div>
  );
}

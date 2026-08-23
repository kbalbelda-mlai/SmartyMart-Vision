import { useEffect, useState } from 'react';
import { useLocation, useNavigate } from 'react-router-dom';
import { api } from '../api.js';

export function RuntimeChip({ runtime, forceCpu = false, className = '' }) {
  const baseDevice = runtime?.device || {};
  const displayDevice = forceCpu
    ? {
        ...baseDevice,
        device_type: 'CPU',
        device_name: 'CPU display mode for customer checkout',
        status_color: 'red',
        status_label: 'Customer mode uses CPU by default',
        memory_total_human: runtime?.memory?.total_human || 'System RAM',
      }
    : baseDevice;
  const color = displayDevice?.status_color || 'red';
  const env = runtime?.environment || 'Local';
  const device = displayDevice?.device_type || 'CPU';
  const memory = displayDevice?.memory_total_human || runtime?.memory?.total_human || 'Memory unknown';
  const ram = runtime?.memory?.total_human ? `RAM ${runtime.memory.total_human}` : 'RAM unknown';
  const disk = runtime?.runtime_disk?.free_human && runtime?.runtime_disk?.total_human
    ? `Runtime disk ${runtime.runtime_disk.free_human}/${runtime.runtime_disk.total_human} free`
    : 'Runtime disk unknown';
  return (
    <div className={`runtime-chip runtime-${color} ${className}`} title={`${env} · ${device} · ${memory} · ${ram} · ${disk}`}>
      <span className="device-light" />
      <span>{env}</span>
      <b>{device}</b>
      <small>{memory}</small>
    </div>
  );
}

export default function TopBar({ forceCpu = false }) {
  const navigate = useNavigate();
  const location = useLocation();
  const [runtime, setRuntime] = useState(null);
  const [returnIconLoaded, setReturnIconLoaded] = useState(false);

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

  function goBack() {
    if (location.pathname === '/customer' || location.pathname === '/admin') {
      navigate('/');
      return;
    }

    if (window.history.length > 1) {
      navigate(-1);
    } else {
      navigate('/admin');
    }
  }

  return (
    <header className="topbar">
      <button type="button" className="brand-mark brand-button" onClick={() => navigate('/')} aria-label="Return to landing page">
        <span>SMARTYMART</span><em>Vision</em>
      </button>
      <div className="topbar-right">
        <RuntimeChip runtime={runtime} forceCpu={forceCpu} />
        <button type="button" className={`return-image-placeholder ${returnIconLoaded ? 'icon-loaded' : ''}`} onClick={goBack} title="Return to previous page" aria-label="Return to previous page">
          <img className="icon-img" src="/assets/icons/return.png" alt="" onLoad={() => setReturnIconLoaded(true)} onError={(event) => { setReturnIconLoaded(false); event.currentTarget.style.display = 'none'; }} />
          {!returnIconLoaded && <span>IMG</span>}
        </button>
      </div>
    </header>
  );
}

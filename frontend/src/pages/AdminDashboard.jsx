import { useEffect, useMemo, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import TopBar from '../components/TopBar.jsx';
import { api } from '../api.js';

function SideButton({ label, onClick }) {
  return <button className="side-button text-only-side-button" onClick={onClick}>{label}</button>;
}

function todayString() {
  const d = new Date();
  const offset = d.getTimezoneOffset();
  const local = new Date(d.getTime() - offset * 60 * 1000);
  return local.toISOString().slice(0, 10);
}

function shiftDate(dateText, days) {
  const d = dateText ? new Date(`${dateText}T00:00:00`) : new Date();
  d.setDate(d.getDate() + days);
  const offset = d.getTimezoneOffset();
  const local = new Date(d.getTime() - offset * 60 * 1000);
  return local.toISOString().slice(0, 10);
}

function formatPeso(value) {
  return `₱${Number(value || 0).toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
}

function shortDate(value) {
  if (!value) return '';
  const parts = String(value).split('-');
  if (parts.length !== 3) return value;
  return `${parts[1]}/${parts[2]}`;
}

function EmptyChart({ text }) {
  return <div className="empty-chart-note">{text}</div>;
}

function TotalSalesAreaChart({ data = [] }) {
  const width = 760;
  const height = 220;
  const pad = { left: 54, right: 18, top: 18, bottom: 34 };
  const innerW = width - pad.left - pad.right;
  const innerH = height - pad.top - pad.bottom;
  const values = data.map((d) => Number(d.total_sales || 0));
  const maxY = Math.max(1, ...values);
  const points = data.map((d, i) => {
    const x = pad.left + (data.length <= 1 ? innerW / 2 : (i / (data.length - 1)) * innerW);
    const y = pad.top + innerH - (Number(d.total_sales || 0) / maxY) * innerH;
    return { ...d, x, y };
  });
  const linePath = points.map((p, i) => `${i === 0 ? 'M' : 'L'} ${p.x.toFixed(1)} ${p.y.toFixed(1)}`).join(' ');
  const areaPath = points.length
    ? `${linePath} L ${points.at(-1).x.toFixed(1)} ${(pad.top + innerH).toFixed(1)} L ${points[0].x.toFixed(1)} ${(pad.top + innerH).toFixed(1)} Z`
    : '';

  if (!data.length) return <EmptyChart text="No sales data yet." />;

  return (
    <svg className="analytics-svg" viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Total sales line chart">
      <line x1={pad.left} y1={pad.top + innerH} x2={width - pad.right} y2={pad.top + innerH} className="axis-line" />
      <line x1={pad.left} y1={pad.top} x2={pad.left} y2={pad.top + innerH} className="axis-line" />
      {[0, 0.5, 1].map((ratio) => {
        const y = pad.top + innerH - ratio * innerH;
        const label = formatPeso(maxY * ratio).replace('.00', '');
        return (
          <g key={ratio}>
            <line x1={pad.left} y1={y} x2={width - pad.right} y2={y} className="grid-line" />
            <text x={pad.left - 8} y={y + 4} textAnchor="end" className="axis-label">{label}</text>
          </g>
        );
      })}
      {areaPath && <path d={areaPath} className="sales-area-fill" />}
      {linePath && <path d={linePath} className="sales-line" />}
      {points.map((p) => <circle key={p.date} cx={p.x} cy={p.y} r="3.5" className="sales-point" />)}
      {points.map((p, i) => (
        i % Math.max(1, Math.ceil(points.length / 7)) === 0 || i === points.length - 1
          ? <text key={`label-${p.date}`} x={p.x} y={height - 10} textAnchor="middle" className="axis-label">{shortDate(p.date)}</text>
          : null
      ))}
    </svg>
  );
}

function ItemSalesGroupedChart({ data = [], itemNames = [], itemDates = [] }) {
  const width = 760;
  const height = 230;
  const pad = { left: 45, right: 14, top: 18, bottom: 44 };
  const innerW = width - pad.left - pad.right;
  const innerH = height - pad.top - pad.bottom;
  const names = itemNames.slice(0, 8);
  const days = itemDates.slice(0, 5);
  const valueMap = new Map(data.map((r) => [`${r.date}|||${r.item_name}`, Number(r.item_count || 0)]));
  const maxY = Math.max(1, ...data.map((r) => Number(r.item_count || 0)));
  const dayBand = days.length ? innerW / days.length : innerW;
  const gap = 6;
  const barW = names.length ? Math.max(4, (dayBand - gap * 2) / names.length) : 0;
  const palette = ['#366AC0', '#7BADE9', '#7F68D8', '#58A6A6', '#F5A23A', '#A063C7', '#239B72', '#C96F86'];

  if (!days.length || !names.length) return <EmptyChart text="No item sales yet for this date window." />;

  return (
    <div className="grouped-chart-wrap">
      <svg className="analytics-svg" viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Item sales grouped bar chart">
        <line x1={pad.left} y1={pad.top + innerH} x2={width - pad.right} y2={pad.top + innerH} className="axis-line" />
        <line x1={pad.left} y1={pad.top} x2={pad.left} y2={pad.top + innerH} className="axis-line" />
        {[0, 0.5, 1].map((ratio) => {
          const y = pad.top + innerH - ratio * innerH;
          return (
            <g key={ratio}>
              <line x1={pad.left} y1={y} x2={width - pad.right} y2={y} className="grid-line" />
              <text x={pad.left - 8} y={y + 4} textAnchor="end" className="axis-label">{Math.round(maxY * ratio)}</text>
            </g>
          );
        })}
        {days.map((day, dayIdx) => {
          const baseX = pad.left + dayIdx * dayBand + gap;
          return (
            <g key={day}>
              {names.map((name, nameIdx) => {
                const val = valueMap.get(`${day}|||${name}`) || 0;
                const h = (val / maxY) * innerH;
                const x = baseX + nameIdx * barW;
                const y = pad.top + innerH - h;
                return <rect key={`${day}-${name}`} x={x} y={y} width={Math.max(3, barW - 2)} height={h} rx="2" fill={palette[nameIdx % palette.length]} />;
              })}
              <text x={pad.left + dayIdx * dayBand + dayBand / 2} y={height - 14} textAnchor="middle" className="axis-label">{shortDate(day)}</text>
            </g>
          );
        })}
      </svg>
      <div className="chart-legend compact-legend">
        {names.map((name, i) => (
          <span key={name}><i style={{ background: palette[i % palette.length] }} />{name}</span>
        ))}
      </div>
    </div>
  );
}

export default function AdminDashboard() {
  const navigate = useNavigate();
  const user = JSON.parse(localStorage.getItem('smartymart_user') || '{"username":"Admin"}');
  const [logs, setLogs] = useState([]);
  const defaultToday = useMemo(() => todayString(), []);
  const [cardDate, setCardDate] = useState(defaultToday);
  const [totalEndDate, setTotalEndDate] = useState(defaultToday);
  const [totalStartDate, setTotalStartDate] = useState(() => shiftDate(defaultToday, -13));
  const [itemStartDate, setItemStartDate] = useState(() => shiftDate(defaultToday, -4));
  const [analytics, setAnalytics] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  useEffect(() => {
    api.healthLogs().then(setLogs).catch(() => {});
  }, []);

  useEffect(() => {
    let alive = true;
    setLoading(true);
    setError('');
    api.dashboardAnalytics({
      total_start_date: totalStartDate,
      total_end_date: totalEndDate,
      item_start_date: itemStartDate,
      item_window_days: 5,
      card_date: cardDate,
    })
      .then((data) => { if (alive) setAnalytics(data); })
      .catch((err) => { if (alive) setError(err.message || 'Unable to load analytics.'); })
      .finally(() => { if (alive) setLoading(false); });
    return () => { alive = false; };
  }, [totalStartDate, totalEndDate, itemStartDate, cardDate]);

  const cards = analytics?.cards || { total_sales: 0, items_sold: 0, number_of_transactions: 0 };
  const itemEnd = analytics?.filters?.item_end_date || shiftDate(itemStartDate, 4);

  return (
    <div className="admin-page">
      <TopBar />
      <main className="admin-shell analytics-admin-shell">
        <aside className="admin-side">
          <div className="admin-greeting">
            <p>Hello,</p>
            <h2>{user.username}</h2>
          </div>

          <SideButton label="Items" onClick={() => navigate('/admin/items')} />
          <SideButton label="Users" onClick={() => navigate('/admin/users')} />
          <SideButton label="Update Model" onClick={() => navigate('/admin/model-update')} />

          <div className="log-box compact-health-box">
            <div className="panel-title">Health Log</div>
            <div className="log-scroll compact-health-scroll">
              {logs.length === 0 && <p>No active warnings yet.</p>}
              {logs.map((log) => (
                <p key={log.log_id}><b>{log.severity}</b> — {log.message}</p>
              ))}
            </div>
          </div>
        </aside>

        <section className="dashboard-area analytics-dashboard-area">
          <div className="dashboard-heading analytics-heading-row">
            <div>
              <p>Admin Overview</p>
              <h1>Dashboard and Analytics</h1>
            </div>
            <button className="small secondary" onClick={() => {
              setCardDate(defaultToday);
              setTotalEndDate(defaultToday);
              setTotalStartDate(shiftDate(defaultToday, -13));
              setItemStartDate(shiftDate(defaultToday, -4));
            }}>Today</button>
          </div>

          {error && <div className="error compact-error">{error}</div>}
          {loading && <div className="message compact-error">Loading analytics...</div>}

          <div className="analytics-filter-strip">
            <label>Date Cards
              <input type="date" value={cardDate} onChange={(e) => setCardDate(e.target.value)} />
            </label>
            <label>Total Sales From
              <input type="date" value={totalStartDate} onChange={(e) => setTotalStartDate(e.target.value)} />
            </label>
            <label>Total Sales To
              <input type="date" value={totalEndDate} onChange={(e) => setTotalEndDate(e.target.value)} />
            </label>
            <label>Item Sales Start
              <input type="date" value={itemStartDate} onChange={(e) => setItemStartDate(e.target.value)} />
            </label>
          </div>

          <div className="analytics-name-cards">
            <div className="name-card">
              <span>Selected Date Sales</span>
              <b>{formatPeso(cards.total_sales)}</b>
              <small>{cards.date || cardDate}</small>
            </div>
            <div className="name-card">
              <span>Items Sold</span>
              <b>{Number(cards.items_sold || 0).toLocaleString()}</b>
              <small>{cards.date || cardDate}</small>
            </div>
            <div className="name-card">
              <span>Number of Transactions</span>
              <b>{Number(cards.number_of_transactions || 0).toLocaleString()}</b>
              <small>{cards.date || cardDate}</small>
            </div>
          </div>

          <div className="analytics-one-page-grid">
            <article className="analytics-chart-panel total-sales-panel">
              <div className="chart-title-row">
                <div>
                  <h3>Total Sales</h3>
                  <p>X-axis: Date · Y-axis: Total Sales</p>
                </div>
              </div>
              <TotalSalesAreaChart data={analytics?.total_sales_series || []} />
            </article>

            <article className="analytics-chart-panel item-sales-panel">
              <div className="chart-title-row">
                <div>
                  <h3>Sales by Item</h3>
                  <p>5-day display: {itemStartDate} to {itemEnd}</p>
                </div>
              </div>
              <ItemSalesGroupedChart
                data={analytics?.item_sales_series || []}
                itemNames={analytics?.item_names || []}
                itemDates={analytics?.item_dates || []}
              />
            </article>
          </div>
        </section>
      </main>
    </div>
  );
}

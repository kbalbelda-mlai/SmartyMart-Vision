import { useEffect, useMemo, useRef, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import TopBar from '../components/TopBar.jsx';
import { api } from '../api.js';

const DEFAULT_THRESHOLD = 0.40;
const STABLE_FRAME_COUNT = 3;
const STABLE_SECONDS = 0.75;
const COOLDOWN_MS = 3000;
const ACCEPT_FLASH_MS = 650;
const SCAN_INTERVAL_MS = 350;
const LIVE_LOOP_LABEL = 'Live scanner loop';

function money(value) {
  return `₱${Number(value || 0).toFixed(2)}`;
}

function beep() {
  try {
    const AudioContext = window.AudioContext || window.webkitAudioContext;
    const ctx = new AudioContext();
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = 'sine';
    osc.frequency.value = 880;
    gain.gain.value = 0.055;
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start();
    window.setTimeout(() => { osc.stop(); ctx.close(); }, 120);
  } catch {
    // Some browsers block audio until the first user interaction. Scanning still works.
  }
}

function speakCheckoutTotal(total) {
  try {
    if (!window.speechSynthesis) return;
    window.speechSynthesis.cancel();
    const utterance = new SpeechSynthesisUtterance(`Checkout complete. Your total is ${money(total)}.`);
    utterance.rate = 0.92;
    utterance.pitch = 1.0;
    window.speechSynthesis.speak(utterance);
  } catch {
    // Voice is optional. Checkout should never fail because speech synthesis is unavailable.
  }
}

function IconImage({ file }) {
  const [loaded, setLoaded] = useState(false);
  return (
    <span className={`action-icon-box ${loaded ? 'icon-loaded' : ''}`} aria-hidden="true">
      <img src={`/assets/icons/${file}`} alt="" onLoad={() => setLoaded(true)} onError={(event) => { setLoaded(false); event.currentTarget.style.display = 'none'; }} />
      {!loaded && <span>IMG</span>}
    </span>
  );
}

function ScannerButton({ icon, title, subtitle, className = '', ...props }) {
  return (
    <button type="button" className={`scanner-action-button ${className}`} {...props}>
      <IconImage file={icon} />
      <span className="scanner-action-copy"><b>{title}</b><small>{subtitle}</small></span>
    </button>
  );
}

function OverlayBox({ detection, mode }) {
  if (!detection?.bbox_xyxy_norm) return null;
  const [x1, y1, x2, y2] = detection.bbox_xyxy_norm;
  const labelPrefix = mode === 'raw' ? 'RAW' : mode === 'unmatched' ? 'UNMATCHED' : '';
  const labelText = `${labelPrefix ? `${labelPrefix} · ` : ''}${detection.item_name} · ${(Number(detection.confidence || 0) * 100).toFixed(0)}%`;
  return (
    <div
      className={`detection-overlay-box ${mode === 'accepted' ? 'accepted' : mode === 'raw' ? 'raw' : mode === 'unmatched' ? 'unmatched' : 'pending'}`}
      style={{ left: `${x1 * 100}%`, top: `${y1 * 100}%`, width: `${Math.max(0.05, x2 - x1) * 100}%`, height: `${Math.max(0.05, y2 - y1) * 100}%` }}
    >
      <span>{labelText}</span>
    </div>
  );
}

function ConfirmModal({ open, title, body, danger = false, busy = false, confirmLabel = 'Proceed', onCancel, onConfirm }) {
  if (!open) return null;
  return (
    <div className="modal-backdrop scanner-modal-backdrop">
      <div className="modal compact-dialog scanner-confirm-dialog">
        <div className="modal-heading compact-modal-heading">
          <p>{danger ? 'Confirmation Required' : 'Transaction Confirmation'}</p>
          <h2>{title}</h2>
        </div>
        <p className="scanner-dialog-copy">{body}</p>
        <div className="modal-actions modal-compact-actions">
          <button type="button" className="secondary" disabled={busy} onClick={onCancel}>No</button>
          <button type="button" className={danger ? 'danger' : ''} disabled={busy} onClick={onConfirm}>{busy ? 'Saving...' : confirmLabel}</button>
        </div>
      </div>
    </div>
  );
}

function CheckoutSummaryModal({ summary, onClose }) {
  if (!summary) return null;
  return (
    <div className="modal-backdrop scanner-modal-backdrop">
      <div className="modal compact-dialog scanner-summary-dialog">
        <div className="modal-heading compact-modal-heading">
          <p>Checkout Complete</p>
          <h2>Total Spent</h2>
        </div>
        <div className="checkout-total-display">{money(summary.total)}</div>
        <p className="scanner-dialog-copy">Transaction {summary.transaction_id || summary.local_transaction_id} has been saved under {summary.cashier || 'Cashier'}.</p>
        <div className="modal-actions modal-compact-actions">
          <button type="button" onClick={onClose}>Done</button>
        </div>
      </div>
    </div>
  );
}

function stateLabel(transactionActive, scanState) {
  if (!transactionActive) return 'Waiting for start';
  if (scanState === 'cooldown') return 'Item accepted · cooling down';
  if (scanState === 'hold') return 'Scanner paused';
  return 'Scanning';
}

function stateClass(transactionActive, scanState) {
  if (!transactionActive) return 'not-started';
  if (scanState === 'cooldown') return 'cooldown';
  if (scanState === 'hold') return 'hold';
  return 'scanning';
}

export default function CustomerPOS() {
  const navigate = useNavigate();
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const streamRef = useRef(null);
  const scanTimerRef = useRef(null);
  const acceptingRef = useRef(false);
  const scanStateRef = useRef('idle');
  const transactionActiveRef = useRef(false);
  const lastAcceptedAtRef = useRef(0);
  const modelReadyRef = useRef(false);
  const modelInfoRef = useRef({ confidence_threshold: DEFAULT_THRESHOLD, iou_threshold: 0.45 });
  const scanTickRef = useRef(0);

  const [cashier, setCashier] = useState(() => {
    try { return JSON.parse(localStorage.getItem('smartymart_cashier_user') || 'null'); } catch { return null; }
  });
  const [cart, setCart] = useState([]);
  const [history, setHistory] = useState([]);
  const [streamActive, setStreamActive] = useState(false);
  const [scanState, setScanState] = useState('idle');
  const [transactionActive, setTransactionActive] = useState(false);
  const [message, setMessage] = useState('Press START to begin scanning.');
  const [debugMessage, setDebugMessage] = useState('Inference waiting.');
  const [modelInfo, setModelInfo] = useState({ model_available: false, pending_model_update_count: 0 });
  const [modelReady, setModelReady] = useState(false);
  const [pendingDetection, setPendingDetection] = useState(null);
  const [rawDebugDetection, setRawDebugDetection] = useState(null);
  const [acceptedDetection, setAcceptedDetection] = useState(null);
  const [candidate, setCandidate] = useState(null);
  const [lastAcceptedAt, setLastAcceptedAt] = useState(0);
  const [checkingOut, setCheckingOut] = useState(false);
  const [cameraStarting, setCameraStarting] = useState(false);
  const [confirmAction, setConfirmAction] = useState(null);
  const [checkoutSummary, setCheckoutSummary] = useState(null);

  const transactionId = useMemo(() => `TX-${new Date().toISOString().slice(0, 10).replaceAll('-', '')}-${String(Date.now()).slice(-6)}`, []);
  const nowText = useMemo(() => new Date().toLocaleString(), []);
  const total = cart.reduce((sum, row) => sum + row.item_price * row.quantity, 0);

  useEffect(() => {
    modelReadyRef.current = modelReady;
  }, [modelReady]);

  useEffect(() => {
    modelInfoRef.current = modelInfo || { confidence_threshold: DEFAULT_THRESHOLD, iou_threshold: 0.45 };
  }, [modelInfo]);

  useEffect(() => {
    if (!cashier) {
      window.setTimeout(() => navigate('/'), 300);
      return undefined;
    }
    let stopped = false;
    async function loadStatus() {
      try {
        const info = await api.inferenceStatus();
        if (stopped) return;
        setModelReady(Boolean(info.model_available));
        setModelInfo(info);
        if (!info.model_available && transactionActiveRef.current) setMessage('Webcam is ready. Please update the model before scanning items.');
      } catch (error) {
        if (!stopped) setMessage(error.message);
      }
    }
    loadStatus();
    const id = window.setInterval(loadStatus, 30000);
    return () => { stopped = true; window.clearInterval(id); stopCamera(); };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    if (!cashier) return undefined;
    const id = window.setTimeout(() => startCamera(), 450);
    return () => window.clearTimeout(id);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [cashier]);

  function stopCamera() {
    if (scanTimerRef.current) window.clearInterval(scanTimerRef.current);
    scanTimerRef.current = null;
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }
    setStreamActive(false);
    scanStateRef.current = 'idle';
    setScanState('idle');
  }

  async function acquireDefaultWebcam() {
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error('This browser does not expose webcam access. Use the HTTPS application URL in Chrome/Edge.');
    }
    try {
      return await navigator.mediaDevices.getUserMedia({
        video: { facingMode: 'user', width: { ideal: 1280 }, height: { ideal: 720 } },
        audio: false,
      });
    } catch {
      return await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
    }
  }

  async function startCamera() {
    if (!cashier) {
      navigate('/');
      return;
    }
    if (cameraStarting) return;
    setCameraStarting(true);
    try {
      if (!streamRef.current) {
        const stream = await acquireDefaultWebcam();
        streamRef.current = stream;
        setStreamActive(true);
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          videoRef.current.onloadedmetadata = () => videoRef.current?.play?.();
          await videoRef.current.play?.().catch(() => null);
        }
      }
      if (!scanTimerRef.current) {
        scanTimerRef.current = window.setInterval(() => {
          captureAndDetect();
        }, SCAN_INTERVAL_MS);
      }
      setMessage('Press START to begin scanning.');
    } catch (error) {
      setMessage(`Camera unavailable: ${error.message}`);
    } finally {
      setCameraStarting(false);
    }
  }

  function startTransaction() {
    if (transactionActiveRef.current || !streamActive) return;
    transactionActiveRef.current = true;
    setTransactionActive(true);
    scanStateRef.current = 'scanning';
    setScanState('scanning');
    setCandidate(null);
    setPendingDetection(null);
    setRawDebugDetection(null);
    setAcceptedDetection(null);
    const latestModelReady = modelReadyRef.current;
    const latestInfo = modelInfoRef.current || {};
    setMessage(latestModelReady ? 'Scanning. Show an item to the camera.' : 'Webcam is ready. Please update the model before scanning items.');
    setDebugMessage(latestModelReady ? `${LIVE_LOOP_LABEL} started. Sending frames about ${Math.round(1000 / SCAN_INTERVAL_MS)} times per second at ${Math.round(Number(latestInfo.confidence_threshold ?? DEFAULT_THRESHOLD) * 100)}% acceptance threshold.` : 'Model not available yet.');
    window.setTimeout(() => captureAndDetect(), 80);
    beep();
  }

  function resetToStart(nextMessage = 'Cart cleared. Press START to begin again.') {
    setCart([]);
    setHistory([]);
    setCandidate(null);
    setPendingDetection(null);
    setRawDebugDetection(null);
    setAcceptedDetection(null);
    transactionActiveRef.current = false;
    setTransactionActive(false);
    scanStateRef.current = 'idle';
    setScanState('idle');
    setMessage(nextMessage);
    setDebugMessage('Inference waiting.');
  }

  function requestClearAll() {
    if (!transactionActive) return;
    setConfirmAction('clear');
  }

  function clearAllConfirmed() {
    setConfirmAction(null);
    resetToStart('Transaction cleared. Press START to begin again.');
  }

  function undoPrevious() {
    if (history.length === 0) return;
    const last = history[history.length - 1];
    setHistory((prev) => prev.slice(0, -1));
    setCart((prev) => {
      const idx = prev.findIndex((row) => row.item_id === last.item_id);
      if (idx < 0) return prev;
      const next = [...prev];
      if (next[idx].quantity > 1) next[idx] = { ...next[idx], quantity: next[idx].quantity - 1 };
      else next.splice(idx, 1);
      return next;
    });
    setMessage(`Undid previous item: ${last.item_name}.`);
    setDebugMessage('Last accepted item was removed from the cart.');
  }

  function addDetectionToCart(detection) {
    if (!detection?.item_id) return;
    const event = {
      item_id: detection.item_id,
      item_name: detection.item_name,
      item_price: Number(detection.item_price || 0),
      detection_confidence: detection.confidence,
      accepted_at: new Date().toISOString(),
    };
    setHistory((prev) => [...prev, event]);
    setCart((prev) => {
      const idx = prev.findIndex((row) => row.item_id === detection.item_id);
      if (idx >= 0) {
        const next = [...prev];
        next[idx] = { ...next[idx], quantity: next[idx].quantity + 1, detection_confidence: detection.confidence };
        return next;
      }
      return [...prev, { item_id: detection.item_id, item_name: detection.item_name, item_price: Number(detection.item_price || 0), quantity: 1, detection_confidence: detection.confidence }];
    });
    const acceptedAt = Date.now();
    lastAcceptedAtRef.current = acceptedAt;
    setLastAcceptedAt(acceptedAt);
    scanStateRef.current = 'cooldown';
    setScanState('cooldown');
    setAcceptedDetection(detection);
    setPendingDetection(null);
    setRawDebugDetection(null);
    setMessage(`Added: ${detection.item_name}.`);
    setDebugMessage(`Accepted ${detection.item_name} at ${(Number(detection.confidence || 0) * 100).toFixed(0)}%.`);
    beep();
    window.setTimeout(() => setAcceptedDetection(null), ACCEPT_FLASH_MS);
    window.setTimeout(() => {
      if (transactionActiveRef.current) {
        scanStateRef.current = 'scanning';
        setScanState('scanning');
        setMessage('Scanning. Show the next item.');
        setDebugMessage('Ready for the next item.');
      }
    }, COOLDOWN_MS);
  }

  async function captureAndDetect() {
    if (acceptingRef.current) return;
    if (!modelReadyRef.current || !videoRef.current || !canvasRef.current || videoRef.current.readyState < 2) return;
    if (!transactionActiveRef.current || scanStateRef.current !== 'scanning') return;
    if (Date.now() - lastAcceptedAtRef.current < COOLDOWN_MS) return;
    acceptingRef.current = true;
    const tick = scanTickRef.current + 1;
    scanTickRef.current = tick;
    try {
      const video = videoRef.current;
      const canvas = canvasRef.current;
      canvas.width = video.videoWidth || 640;
      canvas.height = video.videoHeight || 480;
      const ctx = canvas.getContext('2d');
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
      const imageData = canvas.toDataURL('image/jpeg', 0.76);
      const latestInfo = modelInfoRef.current || {};
      const threshold = Number(latestInfo.confidence_threshold ?? DEFAULT_THRESHOLD);
      const iou = Number(latestInfo.iou_threshold ?? 0.45);
      setDebugMessage(`${LIVE_LOOP_LABEL}: frame ${tick} sent to CPU inference.`);
      const result = await api.detectFrame({ image_data: imageData, confidence_threshold: threshold, iou_threshold: iou });
      if (!result.model_available) {
        setModelReady(false);
        setMessage(result.message || 'Model is not available.');
        setDebugMessage('No trained model response available from backend.');
        return;
      }
      const detections = result.detections || [];
      const top = detections[0];
      const best = detections.find((row) => row.item_id && row.confidence >= threshold);
      if (!best) {
        setPendingDetection(null);
        setCandidate(null);
        if (top) {
          setRawDebugDetection(top);
          const pct = (Number(top.confidence || 0) * 100).toFixed(0);
          if (top.item_id) {
            setDebugMessage(`Frame ${tick}: raw box found — ${top.item_name} at ${pct}%. Waiting for threshold/stability before adding.`);
          } else {
            setDebugMessage(`Frame ${tick}: raw box found — ${top.item_name} at ${pct}%, but it is not matched to an active item.`);
          }
        } else {
          setRawDebugDetection(null);
          setDebugMessage(result.message || `Frame ${tick} received, but YOLO returned 0 boxes.`);
        }
        return;
      }
      setRawDebugDetection(null);
      setPendingDetection(best);
      const now = Date.now();
      setCandidate((prev) => {
        const same = prev && prev.item_id === best.item_id;
        const next = same
          ? { ...prev, frames: prev.frames + 1, lastSeenAt: now, detection: best }
          : { item_id: best.item_id, frames: 1, firstSeenAt: now, lastSeenAt: now, detection: best };
        const stableByFrames = next.frames >= STABLE_FRAME_COUNT;
        const stableByTime = now - next.firstSeenAt >= STABLE_SECONDS * 1000;
        if ((stableByFrames || stableByTime) && Date.now() - lastAcceptedAtRef.current >= COOLDOWN_MS) {
          window.setTimeout(() => addDetectionToCart(best), 0);
          return null;
        }
        setMessage(`Detecting: ${best.item_name}`);
        setDebugMessage(`Frame ${tick}: ${best.item_name} at ${(Number(best.confidence || 0) * 100).toFixed(0)}%; stabilizing before add.`);
        return next;
      });
    } catch (error) {
      setMessage(`Inference issue: ${error.message}`);
      setDebugMessage('Frame reached backend, but inference failed. Check model/path/logs.');
    } finally {
      acceptingRef.current = false;
    }
  }

  function requestCheckout() {
    if (cart.length === 0 || checkingOut) return;
    setConfirmAction('checkout');
  }

  async function checkoutConfirmed() {
    if (checkingOut || cart.length === 0) return;
    const checkoutTotal = total;
    const localTransactionId = transactionId;
    setCheckingOut(true);
    try {
      const payload = {
        cashier_user_id: cashier?.user_id || null,
        cashier_username: cashier?.username || null,
        items: cart.map((row) => ({ item_id: row.item_id, quantity: row.quantity, detection_confidence: row.detection_confidence || null })),
      };
      const tx = await api.createTransaction(payload);
      setConfirmAction(null);
      setCheckoutSummary({ total: checkoutTotal, transaction_id: tx?.transaction_id, local_transaction_id: localTransactionId, cashier: cashier?.username || 'Cashier' });
      speakCheckoutTotal(checkoutTotal);
      resetToStart(`Transaction saved. Total spent: ${money(checkoutTotal)}.`);
    } catch (error) {
      setMessage(error.message);
    } finally {
      setCheckingOut(false);
    }
  }

  const displayBox = acceptedDetection || pendingDetection || rawDebugDetection;
  const boxMode = acceptedDetection ? 'accepted' : pendingDetection ? 'pending' : rawDebugDetection?.item_id ? 'raw' : 'unmatched';
  const modelUpdateCount = Number(modelInfo.pending_model_update_count || 0);
  const modelLabel = !modelReady ? 'Model not loaded' : modelUpdateCount > 0 ? `Model loaded · ${modelUpdateCount} item${modelUpdateCount === 1 ? '' : 's'} need update` : 'Model loaded';
  const modelStatusClass = !modelReady ? 'model-missing' : modelUpdateCount > 0 ? 'model-warning' : modelInfo.model_warning ? 'model-warning' : 'model-ready';
  const modelDetail = modelReady
    ? `${modelInfo.model_file_name || 'best.pt'} · ${modelInfo.model_matched_item_count ?? 0}/${modelInfo.active_item_count ?? 0} items matched`
    : (modelInfo.model_status_message || 'Complete model update first');
  const cooldownReady = Date.now() - lastAcceptedAt >= COOLDOWN_MS;

  return (
    <div className="kiosk-page refined-pos-page">
      <TopBar forceCpu />
      <main className="pos-screen refined-pos-screen pos-inference-screen elegant-customer-layout scanner-pos-layout">
        <section className="camera-panel refined-camera-panel inference-camera-panel">
          <div className="camera-feed-shell inference-feed-shell">
            <div className="camera-overlay-top elegant-overlay-top scanner-overlay-top">
              <span className={`camera-state-tile scanner-state-tile state-${stateClass(transactionActive, scanState)}`}><span>STATE</span><b>{stateLabel(transactionActive, scanState)}</b></span>
            </div>
            <div className="model-readiness-chip-wrap">
              <span className={`model-readiness-chip ${modelStatusClass}`}>{modelLabel}</span>
              <div className="customer-model-detail">{modelDetail}</div>
            </div>
            <div className="camera-feed-placeholder live-camera-box scanner-live-camera-box">
              <video ref={videoRef} className="camera-video" autoPlay playsInline muted />
              <canvas ref={canvasRef} className="hidden-capture-canvas" />
              {!streamActive && (
                <div className="camera-empty-copy">
                  <span>{cameraStarting ? 'Opening default webcam...' : 'Camera feed placeholder'}</span>
                  <small>The default webcam starts automatically when this page opens.</small>
                </div>
              )}
              {streamActive && !transactionActive && (
                <div className="camera-soft-message scanner-start-message">Press START below to begin the scanner.</div>
              )}
              {streamActive && transactionActive && !modelReady && (
                <div className="camera-soft-message">Webcam is active. Complete Update Model before scanning.</div>
              )}
              <OverlayBox detection={displayBox} mode={boxMode} />
            </div>
          </div>
        </section>

        <aside className="receipt-panel refined-receipt-panel customer-receipt-panel">
          <div className="receipt-card compact-receipt">
            <div className="receipt-title compact-title redesigned-receipt-title no-logo-receipt-title">
              <h2>SmartyMart-Vision Cart</h2>
              <p><span>Cashier</span><b>{cashier?.username || 'None'}</b></p>
              <p><span>Timestamp</span><b>{nowText}</b></p>
              <p><span>Transaction ID</span><b>{transactionId}</b></p>
            </div>

            <div className="receipt-table compact-table receipt-scroll-list">
              <div className="receipt-row receipt-head">
                <span>No.</span><span>Item Name</span><span>Total</span>
              </div>
              {cart.length === 0 && <p className="empty-receipt">No scanned items yet.</p>}
              {cart.map((row, idx) => (
                <div className="receipt-row" key={row.item_id}>
                  <span>{idx + 1}</span>
                  <span>{row.item_name} × {row.quantity}</span>
                  <span>{money(row.item_price * row.quantity)}</span>
                </div>
              ))}
            </div>
          </div>

          <div className="total-card compact-total-card">
            <span>Running Total</span>
            <strong>{money(total)}</strong>
          </div>
        </aside>

        <section className="scanner-control-panel refined-gesture-panel pos-control-panel">
          <div className="scanner-control-heading">Scanner Controls</div>
          <ScannerButton icon="start_scan.png" title="Start" subtitle="Begin scan" onClick={startTransaction} disabled={!streamActive || transactionActive} />
          <ScannerButton icon="clear_cart.png" title="Clear All" subtitle="Reset cart" className="warning" onClick={requestClearAll} disabled={!transactionActive} />
          <ScannerButton icon="undo_item.png" title="Undo" subtitle="Last item" onClick={undoPrevious} disabled={history.length === 0} />
          <ScannerButton icon="checkout.png" title="Checkout" subtitle="End sale" className="checkout" onClick={requestCheckout} disabled={checkingOut || cart.length === 0} />
          <div className="scan-rules-copy scanner-status-copy"><b>{message}</b><small>{debugMessage}</small><br />Cooldown {cooldownReady ? 'ready' : 'active'}</div>
        </section>
      </main>

      <ConfirmModal
        open={confirmAction === 'clear'}
        danger
        title="Clear all items?"
        body="You are about to clear the current cart. This cannot be undone."
        confirmLabel="Yes, Clear All"
        onCancel={() => setConfirmAction(null)}
        onConfirm={clearAllConfirmed}
      />
      <ConfirmModal
        open={confirmAction === 'checkout'}
        title="Proceed to Checkout?"
        body="Are you sure you wish to end this transaction and save the checkout record?"
        confirmLabel="Yes, Checkout"
        busy={checkingOut}
        onCancel={() => setConfirmAction(null)}
        onConfirm={checkoutConfirmed}
      />
      <CheckoutSummaryModal summary={checkoutSummary} onClose={() => setCheckoutSummary(null)} />
    </div>
  );
}

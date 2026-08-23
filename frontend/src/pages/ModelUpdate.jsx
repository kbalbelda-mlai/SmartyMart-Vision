import { useEffect, useRef, useState } from 'react';
import TopBar from '../components/TopBar.jsx';
import { api } from '../api.js';

const MODEL_UPDATE_STEPS = [
  'Generating Data',
  'Model Training and Validation',
  'Producing Metrics',
  'Saving Model',
];

function DeviceBadge({ device }) {
  const color = device?.status_color || 'red';
  return (
    <span className={`device-badge device-${color}`}>
      <span className="device-light" />
      {device?.device_type || 'CPU'} · {device?.status_label || 'CPU only'}
    </span>
  );
}

function TrainingConfirmModal({ counts, itemCount, estimate, loadingEstimate = false, busy = false, batchSize, setBatchSize, onCancel, onConfirm }) {
  const expectedImages = estimate?.expected_images ?? itemCount * 300;
  return (
    <div className="modal-backdrop">
      <div className="modal compact-dialog training-dialog" aria-busy={busy}>
        <div className="modal-heading"><p>Training Confirmation</p><h2>Update YOLO Model</h2></div>
        <div className="training-summary-box">
          <p><b>Status counts:</b> {Object.entries(counts).map(([key, value]) => `${key}: ${value}`).join(', ') || 'No active items'}</p>
          <p><b>Items to include:</b> {itemCount}</p>
          <p><b>Expected synthetic images:</b> {expectedImages}</p>
          {loadingEstimate && <p>Checking runtime disk, memory, and device...</p>}
          {estimate && (
            <>
              <p><b>Estimated disk needed:</b> {estimate.estimated_required_human}</p>
              <p><b>Runtime disk free:</b> {estimate.runtime_disk?.free_human} / {estimate.runtime_disk?.total_human}</p>
              <p><b>Current RAM:</b> {estimate.memory?.used_human || 'Unknown'} / {estimate.memory?.total_human || 'Unknown'}</p>
              <p><b>Device:</b> <DeviceBadge device={estimate.device} /></p>
              <p><b>Runtime folder:</b> <span className="mono-path">{estimate.runtime_root}</span></p>
            </>
          )}
          <p><b>Training config:</b> YOLOv8n, one standard configuration, no hyperparameter tuning.</p>
          <p><b>Epoch cap:</b> {estimate?.training_config?.epochs_cap ?? 300}; <b>Patience:</b> {estimate?.training_config?.early_stopping_patience ?? 50}</p>
          <p><b>Default requested batch size:</b> {estimate?.training_config?.requested_batch_size ?? 512}; <b>Batch cap:</b> {estimate?.training_config?.batch_cap ?? 2048}; <b>CPU fallback:</b> batch 1</p>
          <label className="compact-field-label">Starting batch size
            <input
              type="number"
              min="1"
              max={estimate?.training_config?.batch_cap ?? 2048}
              value={batchSize}
              disabled={busy}
              onChange={(event) => setBatchSize(event.target.value)}
            />
          </label>
          <p className="tiny-note">For CUDA/MPS, the backend starts from this value, then auto-reduces by powers of two if memory fails. CPU fallback uses batch 1 for stability.</p>
          <p><b>Synthetic generation:</b> {estimate?.synthetic_generation?.parallel_mode || 'auto'} mode; {estimate?.synthetic_generation?.parallel_workers_setting ?? 4} worker setting.</p>
          <p><b>Warning:</b> Synthetic data runs on runtime disk, then a workspace dataset cache is saved before training. Final model, metrics, logs, and write-up samples are saved to the workspace.</p>
        </div>
        <p className="dialog-copy">Proceed with synthetic dataset generation and YOLOv8n training?</p>
        <div className="modal-actions modal-compact-actions">
          <button type="button" className="secondary" disabled={busy} onClick={onCancel}>Cancel</button>
          <button type="button" disabled={busy || itemCount === 0} onClick={onConfirm}>{busy ? 'Starting...' : 'Proceed'}</button>
        </div>
      </div>
    </div>
  );
}

function ProgressModal({ job, pollProblem, onClose }) {
  const status = job?.status || 'queued';
  const stepIndex = job?.step_index || 1;
  const overallPercent = Math.max(0, Math.min(100, Number(job?.overall_percent || 0)));
  const currentStepPercent = Math.max(0, Math.min(100, Number(job?.current_step_percent || 0)));
  const isDone = ['completed', 'failed', 'stalled', 'disconnected'].includes(status);
  const isProblem = ['failed', 'stalled', 'disconnected'].includes(status) || pollProblem;
  const heading = status === 'failed'
    ? 'Update Failed'
    : status === 'stalled'
      ? 'Runtime Timed Out / Job Stalled'
      : status === 'disconnected'
        ? 'Runtime Disconnected'
        : status === 'completed'
          ? 'Model Update Complete'
          : 'Updating Model';

  return (
    <div className="modal-backdrop">
      <div className={`modal training-progress-dialog ${isProblem ? 'progress-problem' : ''}`}>
        <div className="modal-heading"><p>Model Update Progress</p><h2>{heading}</h2></div>
        <div className="progress-header-row">
          {!isDone && <div className="loading-ring" aria-label="Loading" />}
          <div>
            <p className="progress-action-text">{job?.current_action || 'Preparing job...'}</p>
            <p className="tiny-note">Job ID: {job?.job_id || 'pending'}</p>
            <p className="tiny-note">Elapsed: {job?.elapsed_human || '0s'}</p>
            {job?.training_alive_hint && status === 'running' && (
              <p className="tiny-note training-alive-note">{job.training_alive_hint}</p>
            )}
            {job?.epoch && (
              <p className="tiny-note">Current training epoch: {job.epoch} / {job.epochs || 300}</p>
            )}
            {job?.checkpoint_saved_epoch && (
              <p className="tiny-note">Latest model update: epoch {job.checkpoint_saved_epoch}</p>
            )}
            {job?.latest_checkpoint?.latest_checkpoint_name && (
              <p className="tiny-note">Latest model file: {job.latest_checkpoint.latest_checkpoint_name}</p>
            )}
                        {job?.training_progress_stale_seconds !== undefined && (
              <p className="tiny-note">Waiting for next update: {Math.round(job.training_progress_stale_seconds)}s</p>
            )}
          </div>
        </div>

        {pollProblem && (
          <div className={`connection-warning ${pollProblem.level || 'warning'}`}>
            <b>{pollProblem.title}</b>
            <span>{pollProblem.message}</span>
          </div>
        )}
        {status === 'stalled' && (
          <div className="connection-warning danger">
            <b>Backend heartbeat timed out</b>
            <span>No backend heartbeat was received within the timeout window. The backend runtime may have disconnected, timed out, or the job may have stalled.</span>
          </div>
        )}
        {status === 'disconnected' && (
          <div className="connection-warning danger">
            <b>Frontend lost contact with backend</b>
            <span>The UI can no longer reach the backend. Check the backend runtime and runtime logs before restarting.</span>
          </div>
        )}

        <div className="step-list">
          {MODEL_UPDATE_STEPS.map((label, idx) => {
            const current = idx + 1 === stepIndex;
            const done = idx + 1 < stepIndex || status === 'completed';
            const pending = idx + 1 > stepIndex && !['failed', 'stalled', 'disconnected'].includes(status);
            return (
              <div key={label} className={`step-step ${current ? 'active' : ''} ${done ? 'done' : ''} ${pending ? 'pending' : ''}`}>
                <span className="step-number">{idx + 1}</span>
                <span>{label}</span>
                {idx + 1 > stepIndex && <em>Pending</em>}
              </div>
            );
          })}
        </div>

        <div className="progress-block">
          <div className="progress-line"><span>Overall</span><b>{overallPercent.toFixed(1)}%</b></div>
          <div className="progress-track"><div className="progress-fill" style={{ width: `${overallPercent}%` }} /></div>
        </div>
        <div className="progress-block">
          <div className="progress-line"><span>Current step</span><b>{currentStepPercent.toFixed(1)}%</b></div>
          <div className="progress-track"><div className="progress-fill" style={{ width: `${currentStepPercent}%` }} /></div>
        </div>

        <div className="job-log-box">
          {(job?.logs || []).slice(-12).map((line, idx) => <p key={`${idx}-${line}`}>{line}</p>)}
        </div>

        {job?.summary && (
          <div className="generation-result-card compact-result-card">
            <p><b>Generated images:</b> {job.summary?.dataset?.actual_generated_images || job.summary?.actual_generated_images}</p>
            <p><b>Model:</b> <span className="mono-path">{job.summary?.latest_model_dir || 'pending'}</span></p>
            <p><b>Training artifacts:</b> <span className="mono-path">{job.summary?.training_dir || job.summary?.documentation_dir || job.summary?.latest_dir}</span></p>
          </div>
        )}
        {job?.error && <p className="error-message">{job.error}</p>}
        <div className="modal-actions modal-compact-actions">
          <button type="button" disabled={!isDone} onClick={onClose}>{isDone ? 'Close' : 'Running...'}</button>
        </div>
      </div>
    </div>
  );
}


function InferenceSettingsPanel({ settings, onSaved }) {
  const [confidence, setConfidence] = useState('0.40');
  const [iou, setIou] = useState('0.45');
  const [stableSeconds, setStableSeconds] = useState('1.0');
  const [saving, setSaving] = useState(false);
  const [message, setMessage] = useState('');

  useEffect(() => {
    if (!settings) return;
    setConfidence(String(Number(settings.confidence_threshold ?? 0.40).toFixed(2)));
    setIou(String(Number(settings.iou_threshold ?? 0.45).toFixed(2)));
    setStableSeconds(String(Number(settings.stable_detection_seconds ?? 1.0).toFixed(1)));
  }, [settings]);

  async function saveSettings() {
    setSaving(true);
    setMessage('Saving inference settings...');
    try {
      const payload = {
        confidence_threshold: Math.max(0.01, Math.min(1, Number(confidence) || 0.40)),
        iou_threshold: Math.max(0.01, Math.min(1, Number(iou) || 0.45)),
        stable_detection_seconds: Math.max(0.1, Math.min(10, Number(stableSeconds) || 1.0)),
      };
      const updated = await api.updateInferenceSettings(payload);
      setMessage(`Saved. Customer scanner threshold is now ${(Number(updated.confidence_threshold || payload.confidence_threshold) * 100).toFixed(0)}%.`);
      if (onSaved) await onSaved();
    } catch (error) {
      setMessage(error.message);
    } finally {
      setSaving(false);
    }
  }

  return (
    <div className="inference-settings-card">
      <div className="settings-card-heading">
        <div>
          <h3>Inference Settings</h3>
          <p>Adjust scanner sensitivity from the admin interface.</p>
        </div>
        <span className="cpu-chip">Customer inference: CPU</span>
      </div>
      <div className="inference-settings-grid">
        <label>Confidence threshold
          <input type="number" min="0.01" max="1" step="0.01" value={confidence} disabled={saving} onChange={(event) => setConfidence(event.target.value)} />
          <small>Try 0.40, 0.20, or 0.05 while debugging.</small>
        </label>
        <label>IoU threshold
          <input type="number" min="0.01" max="1" step="0.01" value={iou} disabled={saving} onChange={(event) => setIou(event.target.value)} />
          <small>Default 0.45.</small>
        </label>
        <label>Stability seconds
          <input type="number" min="0.1" max="10" step="0.1" value={stableSeconds} disabled={saving} onChange={(event) => setStableSeconds(event.target.value)} />
          <small>Higher = fewer accidental cart additions.</small>
        </label>
      </div>
      <div className="settings-actions-row">
        <button type="button" disabled={saving} onClick={saveSettings}>{saving ? 'Saving...' : 'Save Scanner Settings'}</button>
        {message && <span className="settings-message">{message}</span>}
      </div>
    </div>
  );
}

export default function ModelUpdate() {
  const [rows, setRows] = useState([]);
  const [msg, setMsg] = useState('');
  const [generationSummary, setGenerationSummary] = useState(null);
  const [trainingRuns, setTrainingRuns] = useState([]);
  const [resumableRuns, setResumableRuns] = useState([]);
  const [modelDiagnostics, setModelDiagnostics] = useState(null);
  const [confirmOpen, setConfirmOpen] = useState(false);
  const [loadingSummary, setLoadingSummary] = useState(false);
  const [startingJob, setStartingJob] = useState(false);
  const [estimate, setEstimate] = useState(null);
  const [loadingEstimate, setLoadingEstimate] = useState(false);
  const [jobId, setJobId] = useState(null);
  const [job, setJob] = useState(null);
  const [requestedBatchSize, setRequestedBatchSize] = useState('512');
  const [pollProblem, setPollProblem] = useState(null);
  const lastSuccessfulPollRef = useRef(Date.now());

  async function loadSummary() {
    setLoadingSummary(true);
    try {
      setRows(await api.updateSummary());
    } catch (error) {
      setMsg(error.message);
    } finally {
      setLoadingSummary(false);
    }
  }

  async function loadTrainingRuns() {
    try {
      setTrainingRuns(await api.trainingRuns());
    } catch (error) {
      // Do not block the model update page if the history table fails.
      console.warn(error);
    }
  }

  async function loadResumableRuns() {
    try {
      const payload = await api.resumableTraining();
      setResumableRuns(payload?.resumable_runs || []);
    } catch (error) {
      console.warn(error);
    }
  }


  async function loadModelDiagnostics() {
    try {
      const payload = await api.inferenceStatus();
      setModelDiagnostics(payload);
    } catch (error) {
      console.warn(error);
    }
  }

  async function recoverActiveRuntimeJob() {
    try {
      const result = await api.activeModelUpdateJob();
      if (result?.active_job) {
        setJob(result.active_job);
        setJobId(result.active_job.job_id);
        setMsg('Recovered active model update job from this running backend session.');
      }
    } catch (error) {
      console.warn(error);
    }
  }

  async function openConfirm() {
    setConfirmOpen(true);
    setEstimate(null);
    setLoadingEstimate(true);
    try {
      const estimatePayload = await api.modelUpdateEstimate();
      setEstimate(estimatePayload);
      setRequestedBatchSize(String(estimatePayload?.training_config?.requested_batch_size ?? 512));
    } catch (error) {
      setMsg(error.message);
    } finally {
      setLoadingEstimate(false);
    }
  }

  useEffect(() => { loadSummary(); loadTrainingRuns(); loadResumableRuns(); loadModelDiagnostics(); recoverActiveRuntimeJob(); }, []);

  useEffect(() => {
    if (!jobId) return undefined;
    let stopped = false;
    let timer = null;
    lastSuccessfulPollRef.current = Date.now();
    setPollProblem(null);

    function schedule(ms = 2000) {
      timer = window.setTimeout(poll, ms);
    }

    async function poll() {
      try {
        const latest = await api.modelUpdateJob(jobId);
        if (stopped) return;
        lastSuccessfulPollRef.current = Date.now();
        setPollProblem(null);
        setJob(latest);
        if (latest.status === 'completed') {
          setGenerationSummary(latest.summary || null);
          setMsg('Model update completed. Model, metrics, and logs were saved to the workspace; completed training cache was cleared.');
          await loadSummary();
          await loadTrainingRuns();
          await loadResumableRuns();
          await loadModelDiagnostics();
          return;
        }
        if (latest.status === 'failed') {
          setMsg(latest.error || 'Model update job failed.');
          return;
        }
        if (latest.status === 'stalled') {
          setMsg(latest.error || 'Runtime timed out or model update job stalled.');
          return;
        }
        schedule(2000);
      } catch (error) {
        if (!stopped) {
          const seconds = Math.round((Date.now() - lastSuccessfulPollRef.current) / 1000);
          if (seconds >= 300) {
            setPollProblem({
              level: 'danger',
              title: 'Runtime disconnected or timed out',
              message: `No successful backend response for ${seconds} seconds. The backend runtime may have disconnected or the server may have stopped.`,
            });
            setJob((prev) => ({
              ...(prev || { job_id: jobId, step_index: 1, overall_percent: 0, current_step_percent: 0, logs: [] }),
              status: 'disconnected',
              current_action: 'Runtime disconnected, timed out, or backend server stopped responding.',
              error: error.message,
            }));
            setMsg('Runtime disconnected, timed out, or backend server stopped responding. Check the backend process before restarting.');
            schedule(5000);
            return;
          }
          if (seconds >= 60) {
            setPollProblem({
              level: 'warning',
              title: 'Waiting for backend heartbeat',
              message: `No successful backend response for ${seconds} seconds. Still retrying; check the backend runtime if this continues.`,
            });
          }
          schedule(3000);
        }
      }
    }

    poll();
    return () => {
      stopped = true;
      if (timer) window.clearTimeout(timer);
    };
  }, [jobId]);

  const counts = rows.reduce((acc, row) => { acc[row.update_status] = (acc[row.update_status] || 0) + 1; return acc; }, {});

  async function resumeTrainingRun(trainingRunId) {
    if (startingJob || job?.status === 'running' || job?.status === 'queued') return;
    setStartingJob(true);
    setMsg(`Starting resume for training run ${trainingRunId}.`);
    setPollProblem(null);
    try {
      const result = await api.resumeTraining(trainingRunId);
      setMsg(result.message);
      setJobId(result.job_id);
      setJob(result.job || null);
    } catch (error) {
      setMsg(error.message);
    } finally {
      setStartingJob(false);
    }
  }

  async function train() {
    if (startingJob || job?.status === 'running' || job?.status === 'queued') return;
    setStartingJob(true);
    setMsg('Starting model update job.');
    setPollProblem(null);
    setGenerationSummary(null);
    try {
      const parsedBatch = Math.max(1, Number.parseInt(requestedBatchSize || '512', 10) || 512);
      const result = await api.requestModelUpdate({ requested_batch_size: parsedBatch });
      setMsg(result.message);
      setJobId(result.job_id);
      setJob(result.job || null);
      setConfirmOpen(false);
    } catch (error) {
      setMsg(error.message);
    } finally {
      setStartingJob(false);
    }
  }

  const activeJobRunning = job?.status === 'queued' || job?.status === 'running';

  return (
    <div className="admin-page">
      <TopBar />
      <main className="manager-page">
        <div className="page-heading"><p>Model Lifecycle</p><h1>Update Model</h1></div>
        <div className="warning-card"><b>Training reminder:</b> This workflow generates the synthetic dataset, trains YOLOv8n, validates metrics, and saves the final model and metrics to the project workspace.</div>
        {modelDiagnostics && (
          <div className="model-diagnostic-card">
            <h3>Loaded Inference Model</h3>
            <div className="model-diagnostic-grid">
              <div><span>Status</span><b>{modelDiagnostics.model_available ? 'Model found' : 'No model found'}</b></div>
              <div><span>File</span><b>{modelDiagnostics.model_file_name || '-'}</b></div>
              <div><span>Classes</span><b>{modelDiagnostics.model_class_count ?? '-'}</b></div>
              <div><span>Matched Items</span><b>{modelDiagnostics.model_matched_item_count ?? 0} / {modelDiagnostics.active_item_count ?? 0}</b></div>
            </div>
            <p className={`model-diagnostic-note ${modelDiagnostics.model_warning ? 'warning' : ''}`}>{modelDiagnostics.model_status_message || 'Model diagnostics unavailable.'}</p>
          </div>
        )}
        <InferenceSettingsPanel settings={modelDiagnostics} onSaved={loadModelDiagnostics} />
        <div className="metric-grid update-metrics">{Object.entries(counts).map(([key, value]) => <div key={key}><span>{key}</span><b>{value}</b></div>)}</div>
        <div className="scroll-panel elegant"><table><thead><tr><th>Item</th><th>Confidence</th><th>Status</th></tr></thead><tbody>{rows.map((row) => <tr key={row.item_id}><td>{row.item_name}</td><td>{Number(row.item_confidence).toFixed(2)}</td><td><span className="status-pill">{row.update_status}</span></td></tr>)}{loadingSummary && <tr><td colSpan="3" className="empty-table-note">Loading model summary...</td></tr>}</tbody></table></div>
        <div className="scroll-panel elegant training-history-panel"><table><thead><tr><th>Run ID</th><th>Status</th><th>Started</th><th>Completed</th><th>Artifacts</th></tr></thead><tbody>{trainingRuns.map((run) => <tr key={run.training_run_id}><td>{run.training_run_id}</td><td><span className="status-pill">{run.status}</span></td><td>{run.started_at || '-'}</td><td>{run.completed_at || '-'}</td><td>{run.artifact_count}</td></tr>)}{trainingRuns.length === 0 && <tr><td colSpan="5" className="empty-table-note">No previous training records yet.</td></tr>}</tbody></table></div>
        {resumableRuns.some((run) => run.can_resume) && (
          <div className="resume-panel warning-card">
            <b>Resumable training detected</b>
            {resumableRuns.filter((run) => run.can_resume).slice(0, 3).map((run) => (
              <div key={run.training_run_id} className="resume-row">
                <span>Run {run.training_run_id}: {run.resume_message || `paused around epoch ${run.last_epoch || '?'} / ${run.epochs_cap || 300}`}</span>
                <button type="button" disabled={startingJob || activeJobRunning} onClick={() => resumeTrainingRun(run.training_run_id)}>Resume</button>
              </div>
            ))}
            <p className="tiny-note">Resume uses the cached the workspace dataset and latest YOLO model checkpoint when an interrupted run is available.</p>
          </div>
        )}
        <button disabled={startingJob || loadingSummary || activeJobRunning} onClick={openConfirm}>{activeJobRunning ? 'Updating...' : startingJob ? 'Starting...' : 'Prompt Retraining'}</button>
        {msg && <p className="message">{msg}</p>}
        {generationSummary && (
          <div className="generation-result-card">
            <h3>Model Update Results</h3>
            <p><b>Images:</b> {generationSummary?.dataset?.actual_generated_images || generationSummary.actual_generated_images}</p>
            <p><b>Active items:</b> {generationSummary?.dataset?.active_item_count || generationSummary.active_item_count}</p>
            <p><b>Model folder:</b> {generationSummary.latest_model_dir || 'Not available'}</p>
            <p><b>Training artifacts:</b> {generationSummary.training_dir || generationSummary.documentation_dir || generationSummary.latest_dir}</p>
            <p className="tiny-note">best.pt, last.pt, final metrics, logs, generation summaries, and write-up samples are saved in the workspace. Completed training cache is cleared after success.</p>
          </div>
        )}
      </main>
      {confirmOpen && <TrainingConfirmModal counts={counts} itemCount={rows.length} estimate={estimate} loadingEstimate={loadingEstimate} busy={startingJob} batchSize={requestedBatchSize} setBatchSize={setRequestedBatchSize} onCancel={() => setConfirmOpen(false)} onConfirm={train} />}
      {job && (job.status === 'queued' || job.status === 'running' || job.status === 'completed' || job.status === 'failed' || job.status === 'stalled' || job.status === 'disconnected') && <ProgressModal job={job} pollProblem={pollProblem} onClose={() => { setJob(null); setJobId(null); }} />}
    </div>
  );
}

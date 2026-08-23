const rawBase = import.meta.env.VITE_API_BASE || '';
const API_BASE = rawBase.replace(/\/$/, '');
const token = () => localStorage.getItem('smartymart_token');

async function request(path, options = {}) {
  const headers = options.body instanceof FormData ? {} : { 'Content-Type': 'application/json' };
  const authToken = token();
  if (authToken) headers.Authorization = `Bearer ${authToken}`;

  const url = `${API_BASE}${path}`;

  let response;
  try {
    response = await fetch(url, {
      ...options,
      headers: { ...headers, ...(options.headers || {}) },
    });
  } catch (networkError) {
    throw new Error(`Network/API connection failed while calling ${path}. Check that the backend server is running.`);
  }

  if (!response.ok) {
    let message = `Request failed: ${response.status}`;
    try {
      const data = await response.json();
      message = data.detail || message;
    } catch {
      try { message = await response.text(); } catch {}
    }
    throw new Error(message);
  }

  return response.json();
}

export const api = {
  login: (payload) => request('/auth/login', { method: 'POST', body: JSON.stringify(payload) }),
  me: () => request('/auth/me'),
  listItems: (includeDeleted = true) => request(`/items?include_deleted=${includeDeleted}`),
  addItemUpload: (formData) => request('/items/upload', { method: 'POST', body: formData }),
  updateItem: (id, formData) => request(`/items/${id}`, { method: 'PATCH', body: formData }),
  deleteItem: (id) => request(`/items/${id}`, { method: 'DELETE' }),
  listUsers: (includeDeleted = true) => request(`/users?include_deleted=${includeDeleted}`),
  addUser: (payload) => request('/users', { method: 'POST', body: JSON.stringify(payload) }),
  updateUser: (id, payload) => request(`/users/${id}`, { method: 'PATCH', body: JSON.stringify(payload) }),
  deleteUser: (id) => request(`/users/${id}`, { method: 'DELETE' }),
  listTransactions: () => request('/transactions'),
  createTransaction: (payload) => request('/transactions', { method: 'POST', body: JSON.stringify(payload) }),
  dashboardSummary: () => request('/dashboard/summary'),
  dashboardAnalytics: (params = {}) => {
    const qs = new URLSearchParams();
    Object.entries(params).forEach(([key, value]) => {
      if (value !== undefined && value !== null && value !== '') qs.set(key, value);
    });
    const query = qs.toString();
    return request(`/dashboard/analytics${query ? `?${query}` : ''}`);
  },
  itemSales: () => request('/dashboard/item-sales'),
  dailySales: () => request('/dashboard/daily-sales'),
  runtimeInfo: () => request('/health/runtime-info'),
  healthLogs: () => request('/model-status/health-logs'),
  actionLogs: () => request('/model-status/action-logs'),
  updateSummary: () => request('/model-status/update-summary'),
  trainingRuns: () => request('/model-status/training-runs?limit=10'),
  modelUpdateEstimate: () => request('/model-status/update-estimate'),
  activeModelUpdateJob: () => request('/model-status/update-jobs/active'),
  requestModelUpdate: (payload = {}) => request('/model-status/update-request', { method: 'POST', body: JSON.stringify(payload) }),
  resumableTraining: () => request('/model-status/resumable-training'),
  resumeTraining: (trainingRunId) => request(`/model-status/resume-training/${trainingRunId}`, { method: 'POST' }),
  modelUpdateJob: (jobId) => request(`/model-status/update-jobs/${jobId}`),
  syntheticLatest: () => request('/model-status/synthetic-latest'),
  inferenceStatus: () => request('/inference/status'),
  inferenceSettings: () => request('/inference/settings'),
  updateInferenceSettings: (payload) => request('/inference/settings', { method: 'PATCH', body: JSON.stringify(payload) }),
  detectFrame: (payload) => request('/inference/detect', { method: 'POST', body: JSON.stringify(payload) }),
  mediaUrl: (relativePath) => `${API_BASE}/media/${String(relativePath || '').replace(/^\/+/, '')}`,
};

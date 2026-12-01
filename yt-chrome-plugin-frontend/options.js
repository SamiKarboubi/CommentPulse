const form = document.getElementById('settings-form');
const apiUrlInput = document.getElementById('api-url');
const apiKeyInput = document.getElementById('api-key');
const maxCommentsInput = document.getElementById('max-comments');
const orderSelect = document.getElementById('order');
const statusEl = document.getElementById('status');

function setStatus(message, ok = true) {
  statusEl.textContent = message;
  statusEl.className = 'save-status ' + (ok ? 'ok' : 'err');
}

function readForm() {
  return {
    apiUrl: normalizeUrl(apiUrlInput.value),
    apiKey: apiKeyInput.value.trim(),
    maxComments: Math.min(1000, Math.max(10, parseInt(maxCommentsInput.value, 10) || 500)),
    order: orderSelect.value,
  };
}

// Remote hosts are optional permissions, granted only for the configured origin.
async function ensureHostPermission(apiUrl) {
  const url = new URL(apiUrl);
  if (url.protocol !== 'http:' && url.protocol !== 'https:') {
    throw new Error('The API URL must start with http:// or https://');
  }
  if (['localhost', '127.0.0.1'].includes(url.hostname)) return;
  const origins = [`${url.protocol}//${url.hostname}/*`];
  const granted = await chrome.permissions.request({ origins });
  if (!granted) throw new Error('Permission to reach ' + url.hostname + ' was denied');
}

form.addEventListener('submit', async (event) => {
  event.preventDefault();
  const settings = readForm();
  try {
    await ensureHostPermission(settings.apiUrl);
    await saveSettings(settings);
    setStatus('Settings saved');
  } catch (err) {
    setStatus(err.message, false);
  }
});

document.getElementById('btn-test').addEventListener('click', async () => {
  const { apiUrl } = readForm();
  setStatus('Testing...');
  try {
    await ensureHostPermission(apiUrl);
    const res = await fetch(`${apiUrl}/health`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    setStatus(`Connected. Model: ${data.model_source}`);
  } catch (err) {
    setStatus('Connection failed: ' + err.message, false);
  }
});

loadSettings().then((settings) => {
  apiUrlInput.value = settings.apiUrl;
  apiKeyInput.value = settings.apiKey;
  maxCommentsInput.value = settings.maxComments;
  orderSelect.value = settings.order;
});

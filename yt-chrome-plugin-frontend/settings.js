// Shared settings helpers for the popup and the options page.
// The backend URL and API key are configured by the user, never hardcoded.

const DEFAULT_SETTINGS = {
  apiUrl: 'http://localhost:5000',
  maxComments: 500,
  order: 'relevance',
};

async function loadSettings() {
  const synced = await chrome.storage.sync.get(DEFAULT_SETTINGS);
  // The API key stays on this device (storage.local is not synced to the Google account).
  const { apiKey = '' } = await chrome.storage.local.get('apiKey');
  return { ...synced, apiUrl: normalizeUrl(synced.apiUrl), apiKey };
}

async function saveSettings({ apiUrl, apiKey, maxComments, order }) {
  await chrome.storage.sync.set({ apiUrl: normalizeUrl(apiUrl), maxComments, order });
  await chrome.storage.local.set({ apiKey });
}

function normalizeUrl(url) {
  return String(url || '').trim().replace(/\/+$/, '');
}

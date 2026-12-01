// ── DOM refs ──────────────────────────────────────────────────────────────────
const $ = (id) => document.getElementById(id);

const notYoutube    = $('not-youtube');
const actionSection = $('action-section');
const loader        = $('loader');
const loaderText    = $('loader-text');
const errorBox      = $('error-box');
const resultsDiv    = $('results');

const TOP_COMMENTS = 30;

let currentVideoId = null;
let settings = null;
let lastAnalysis = null;
const objectUrls = [];

// ── Init ──────────────────────────────────────────────────────────────────────
(async function init() {
  settings = await loadSettings();
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  const videoId = extractVideoId(tab?.url);
  if (!videoId) {
    notYoutube.style.display = 'block';
    return;
  }
  currentVideoId = videoId;
  $('target-hint').textContent = `Up to ${settings.maxComments} comments · API: ${settings.apiUrl}`;
  actionSection.style.display = 'block';
})();

$('btn-analyze').addEventListener('click', () => analyze(currentVideoId));
$('btn-settings').addEventListener('click', () => chrome.runtime.openOptionsPage());
$('btn-export').addEventListener('click', exportCsv);
$('btn-reanalyze').addEventListener('click', () => {
  resultsDiv.style.display = 'none';
  errorBox.style.display = 'none';
  actionSection.style.display = 'block';
});

document.querySelectorAll('.tab').forEach((tab) => {
  tab.addEventListener('click', () => {
    document.querySelectorAll('.tab').forEach((t) => t.classList.toggle('active', t === tab));
    document.querySelectorAll('.tab-panel').forEach((panel) => {
      panel.classList.toggle('active', panel.id === tab.dataset.tab);
    });
  });
});

document.querySelectorAll('#comment-filter button').forEach((button) => {
  button.addEventListener('click', () => {
    document.querySelectorAll('#comment-filter button').forEach((b) => b.classList.toggle('active', b === button));
    renderComments(button.dataset.filter);
  });
});

// ── Utilities ─────────────────────────────────────────────────────────────────
// Supports youtube.com/watch?v=, /shorts/, /live/, /embed/ and youtu.be links.
function extractVideoId(url) {
  if (!url) return null;
  try {
    const u = new URL(url);
    const host = u.hostname.replace(/^(www|m|music)\./, '');
    let id = null;
    if (host === 'youtube.com') {
      id = u.searchParams.get('v');
      const match = u.pathname.match(/^\/(shorts|live|embed)\/([^/?#]+)/);
      if (!id && match) id = match[2];
    } else if (host === 'youtu.be') {
      id = u.pathname.slice(1);
    }
    return id && /^[A-Za-z0-9_-]{11}$/.test(id) ? id : null;
  } catch (_) {
    return null;
  }
}

function showLoader(text) {
  loaderText.textContent = text;
  loader.style.display = 'block';
  errorBox.style.display = 'none';
  resultsDiv.style.display = 'none';
  actionSection.style.display = 'none';
}

function showError(message) {
  loader.style.display = 'none';
  actionSection.style.display = 'block';
  errorBox.style.display = 'block';
  errorBox.textContent = message;
}

const pct = (n, total) => (total === 0 ? 0 : Math.round((n / total) * 100));
const formatNumber = (n) => Number(n || 0).toLocaleString();

function verdict(score) {
  if (score >= 0.5) return 'Very positive';
  if (score >= 0.15) return 'Mostly positive';
  if (score > -0.15) return 'Mixed';
  if (score > -0.5) return 'Mostly negative';
  return 'Very negative';
}

// ── API ───────────────────────────────────────────────────────────────────────
async function api(path, body, { binary = false } = {}) {
  const headers = { 'Content-Type': 'application/json' };
  if (settings.apiKey) headers['X-API-Key'] = settings.apiKey;

  let res;
  try {
    res = await fetch(`${settings.apiUrl}${path}`, { method: 'POST', headers, body: JSON.stringify(body) });
  } catch (_) {
    throw new Error(`Cannot reach the API at ${settings.apiUrl}. Is it running? Check the settings.`);
  }
  if (!res.ok) {
    let message = `${path} failed (HTTP ${res.status})`;
    try { message = (await res.json()).error || message; } catch (_) {}
    throw new Error(message);
  }
  if (!binary) return res.json();
  const url = URL.createObjectURL(await res.blob());
  objectUrls.push(url);
  return url;
}

// Charts are optional: a failed chart shows a note instead of breaking the popup.
async function loadChart(imgId, path, body) {
  const img = $(imgId);
  img.removeAttribute('src');
  img.style.display = 'block';
  img.parentElement.querySelector('.chart-empty')?.remove();
  try {
    img.src = await api(path, body, { binary: true });
  } catch (err) {
    img.style.display = 'none';
    const note = document.createElement('p');
    note.className = 'chart-empty';
    note.textContent = err.message;
    img.after(note);
  }
}

// ── Main flow ─────────────────────────────────────────────────────────────────
async function analyze(videoId) {
  objectUrls.splice(0).forEach((url) => URL.revokeObjectURL(url));
  try {
    showLoader('Fetching and analyzing comments...');
    const result = await api('/analyze', {
      videoId,
      limit: settings.maxComments,
      order: settings.order,
    });
    lastAnalysis = result;

    loader.style.display = 'none';
    renderSummary(result);
    renderComments('all');
    resultsDiv.style.display = 'block';

    const comments = result.comments;
    await Promise.all([
      loadChart('chart-img', '/generate_chart', { sentiment_counts: result.summary.counts }),
      loadChart('trend-img', '/generate_trend_graph', {
        sentiment_data: comments.map((c) => ({ published_at: c.published_at, sentiment: c.sentiment })),
      }),
      loadChart('wordcloud-img', '/generate_wordcloud', { comments: comments.map((c) => c.text) }),
    ]);
  } catch (err) {
    showError(err.message || 'Something went wrong.');
  }
}

// ── Render ────────────────────────────────────────────────────────────────────
function renderSummary({ video, summary }) {
  const { total, counts, score } = summary;

  $('video-title').textContent = video.title || 'Untitled video';
  $('video-meta').textContent =
    `${formatNumber(video.views)} views · ${total} of ${formatNumber(video.comment_count)} comments analyzed`;
  if (video.thumbnail) $('video-thumb').src = video.thumbnail;

  $('score-value').textContent = (score > 0 ? '+' : '') + score.toFixed(2);
  $('score-verdict').textContent = verdict(score);
  $('gauge-marker').style.left = `${((score + 1) / 2) * 100}%`;

  const values = { pos: counts['1'], neu: counts['0'], neg: counts['-1'] };
  for (const [key, value] of Object.entries(values)) {
    $(`count-${key}`).textContent = value;
    $(`pct-${key}`).textContent = `${pct(value, total)}%`;
  }
}

function renderComments(filter) {
  const list = $('comment-list');
  list.replaceChildren();
  if (!lastAnalysis) return;

  const comments = lastAnalysis.comments
    .filter((c) => filter === 'all' || c.label === filter)
    .sort((a, b) => b.likes - a.likes)
    .slice(0, TOP_COMMENTS);

  if (comments.length === 0) {
    const empty = document.createElement('p');
    empty.className = 'chart-empty';
    empty.textContent = 'No comments in this category.';
    list.append(empty);
    return;
  }

  // Comment text is untrusted: only ever inserted with textContent.
  for (const c of comments) {
    const item = document.createElement('div');
    item.className = 'comment';

    const text = document.createElement('div');
    text.className = 'comment-text';
    text.textContent = c.text;

    const meta = document.createElement('div');
    meta.className = 'comment-meta';
    const pill = document.createElement('span');
    pill.className = `pill ${c.label}`;
    pill.textContent = c.label;
    const likes = document.createElement('span');
    likes.textContent = `${formatNumber(c.likes)} likes`;
    meta.append(pill, likes);

    item.append(text, meta);
    list.append(item);
  }
}

// ── Export ────────────────────────────────────────────────────────────────────
function csvCell(value) {
  let text = String(value ?? '');
  // Neutralize spreadsheet formula injection (=, +, -, @ at the start of a cell).
  if (/^[=+\-@\t\r]/.test(text)) text = `'${text}`;
  return `"${text.replace(/"/g, '""')}"`;
}

function exportCsv() {
  if (!lastAnalysis) return;
  const header = ['published_at', 'likes', 'sentiment', 'label', 'text'];
  const rows = lastAnalysis.comments.map((c) =>
    [c.published_at, c.likes, c.sentiment, c.label, c.text].map(csvCell).join(','));
  const blob = new Blob([[header.join(','), ...rows].join('\n')], { type: 'text/csv;charset=utf-8' });

  const link = document.createElement('a');
  link.href = URL.createObjectURL(blob);
  link.download = `commentpulse_${lastAnalysis.video.id}.csv`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}

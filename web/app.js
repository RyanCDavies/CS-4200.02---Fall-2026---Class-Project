const state = {
  socket: null,
  reconnectTimer: null,
  pending: false,
  failed: false,
  sources: { prices: 'demo', news: 'demo', gdelt: '' },
  logs: [],
  losses: {},
  report: null,
  toastTimer: null
};

const byId = id => document.getElementById(id);
const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => Array.from(root.querySelectorAll(selector));

function localDateString(date) {
  const adjusted = new Date(date.getTime() - date.getTimezoneOffset() * 60000);
  return adjusted.toISOString().slice(0, 10);
}

byId('end').value = localDateString(new Date());

function setConnection(connected) {
  const badge = byId('connection');
  badge.classList.toggle('connected', connected);
  badge.classList.toggle('disconnected', !connected);
  badge.innerHTML = `<i></i>${connected ? 'Connected' : 'Reconnecting'}`;
}

function setRunState(kind, message) {
  const indicator = byId('run-indicator');
  indicator.classList.remove('running', 'failed');
  if (kind === 'running') indicator.classList.add('running');
  if (kind === 'failed') indicator.classList.add('failed');
  const label = kind === 'running' ? 'Running' : kind === 'failed' ? 'Needs attention' : 'Idle';
  $('span', indicator).textContent = label;
  byId('run-status').textContent = message;
}

function toast(message, error = false) {
  const node = byId('toast');
  node.textContent = message;
  node.classList.toggle('error', error);
  node.classList.add('show');
  clearTimeout(state.toastTimer);
  state.toastTimer = setTimeout(() => node.classList.remove('show'), 4200);
}

function setPending(active) {
  state.pending = active;
  ['run-analysis', 'download-prices', 'download-news'].forEach(id => {
    byId(id).disabled = active;
  });
  if (active) setRunState('running', 'Working…');
}

function connect() {
  clearTimeout(state.reconnectTimer);
  const scheme = location.protocol === 'https:' ? 'wss:' : 'ws:';
  const socket = new WebSocket(`${scheme}//${location.host}/ws`);
  state.socket = socket;
  socket.addEventListener('open', () => setConnection(true));
  socket.addEventListener('close', () => {
    setConnection(false);
    state.reconnectTimer = setTimeout(connect, 1600);
  });
  socket.addEventListener('error', () => socket.close());
  socket.addEventListener('message', event => {
    let message;
    try {
      message = JSON.parse(event.data);
    } catch {
      toast('Received an unreadable server message.', true);
      return;
    }
    handleMessage(message);
  });
}

function send(payload) {
  if (!state.socket || state.socket.readyState !== WebSocket.OPEN) {
    toast('The server connection is not ready yet.', true);
    return false;
  }
  state.socket.send(JSON.stringify(payload));
  return true;
}

function setSource(kind, path, label) {
  state.sources[kind] = path;
  const node = byId(`${kind}-source`);
  node.textContent = label;
  node.classList.toggle('selected', path !== 'demo');
}

function appendActivity(line) {
  state.logs.push(String(line));
  if (state.logs.length > 5000) state.logs.splice(0, state.logs.length - 5000);
  byId('activity-count').textContent = String(state.logs.length);
  const log = byId('activity-log');
  log.textContent = state.logs.join('\n');
  log.scrollTop = log.scrollHeight;
}

function handleMessage(message) {
  if (message.type === 'connected') return;
  if (message.type === 'progress') {
    byId('run-status').textContent = message.message;
    appendActivity(`• ${message.message}`);
    return;
  }
  if (message.type === 'log') {
    appendActivity(message.message);
    return;
  }
  if (message.type === 'loss') {
    state.losses[message.model] ||= [];
    state.losses[message.model].push(message);
    byId('run-status').textContent =
      `${message.model}: epoch ${message.epoch} · train ${message.train.toFixed(5)} · validation ${message.validation.toFixed(5)}`;
    if ($('.tab.active')?.dataset.view === 'activity') drawLossChart();
    return;
  }
  if (message.type === 'prices_downloaded') {
    state.failed = false;
    setSource('prices', message.path, `${message.rows.toLocaleString()} rows`);
    const text = `${message.cached ? 'Loaded cached' : 'Downloaded'} ${message.rows.toLocaleString()} price rows for ${message.symbols.join(', ')} (${message.start} to ${message.end}).`;
    setRunState('idle', text);
    setPending(false);
    toast(text);
    return;
  }
  if (message.type === 'news_downloaded') {
    state.failed = false;
    setSource('news', message.path, `${message.rows} headlines`);
    const text = `${message.cached ? 'Loaded cached' : 'Downloaded'} ${message.rows} headlines (${message.start} to ${message.end}).`;
    setRunState('idle', text);
    setPending(false);
    toast(text);
    (message.notices || []).forEach(appendActivity);
    (message.preview || []).forEach(row => appendActivity(`${row.date} | ${row.symbol} | ${row.headline}`));
    return;
  }
  if (message.type === 'error') {
    state.failed = true;
    setRunState('failed', message.message);
    setPending(false);
    toast(message.message, true);
    appendActivity(`ERROR: ${message.message}`);
    return;
  }
  if (message.type === 'result') {
    state.report = message.data;
    renderReport(message.data);
    return;
  }
  if (message.type === 'job_complete') {
    setPending(false);
    if (state.failed) setRunState('failed', 'Pipeline failed. Review the activity log for details.');
    else setRunState('idle', 'Pipeline complete. Review the dashboard tabs.');
  }
}

function value(id) {
  return byId(id).value.trim();
}

function startAnalysis() {
  if (state.pending) return;
  state.failed = false;
  const settings = {
    prices: state.sources.prices,
    news: state.sources.news,
    news_sampling: value('gdelt-sampling'),
    train_end: value('train-end'),
    val_end: value('val-end'),
    hidden: value('hidden'),
    lr: value('learning-rate'),
    epochs: value('epochs'),
    weight: value('sentiment-weight'),
    picks: value('picks'),
    cash: value('cash'),
    fee: value('fee'),
    holdings: value('holdings'),
    trees: value('forest-trees'),
    depth: value('forest-depth'),
    sell_only: value('sell-only'),
    tolerance: value('tolerance'),
    trade_quantities: value('trade-quantities'),
    early_stopping: byId('early-stopping').checked
  };
  state.logs = [];
  state.losses = {};
  byId('activity-log').textContent = '';
  byId('activity-count').textContent = '0';
  const accepted = send({ action: 'run', settings, llm: byId('use-qwen').checked });
  if (accepted) setPending(true);
}

function downloadPrices() {
  if (state.pending) return;
  state.failed = false;
  const accepted = send({
    action: 'download_prices',
    tickers: value('tickers'),
    start: value('start'),
    end: value('end'),
    refresh: byId('refresh-cache').checked
  });
  if (accepted) setPending(true);
}

function downloadNews() {
  if (state.pending) return;
  state.failed = false;
  const accepted = send({
    action: 'download_news',
    tickers: value('tickers'),
    count: value('news-count'),
    refresh: byId('refresh-cache').checked,
    mode: value('news-mode'),
    sampling: value('gdelt-sampling'),
    gdelt_path: state.sources.gdelt,
    aliases: value('gdelt-aliases'),
    start: value('start'),
    end: value('end')
  });
  if (accepted) setPending(true);
}

async function uploadCsv(kind, input) {
  const file = input.files[0];
  if (!file) return;
  const data = new FormData();
  data.append('file', file);
  try {
    const response = await fetch(`/api/upload/${kind}`, { method: 'POST', body: data });
    const result = await response.json();
    if (!response.ok) throw new Error(result.detail || 'Upload failed.');
    setSource(kind, result.path, file.name);
    toast(`${file.name}: ${result.rows.toLocaleString()} valid rows uploaded.`);
    setRunState('idle', `${kind === 'prices' ? 'Prices' : 'News'} CSV ready: ${file.name}`);
  } catch (error) {
    state.failed = true;
    toast(error.message, true);
    setRunState('failed', error.message);
  } finally {
    input.value = '';
  }
}

function switchView(name) {
  $$('.tab').forEach(button => button.classList.toggle('active', button.dataset.view === name));
  $$('.view').forEach(view => view.classList.toggle('active', view.id === `view-${name}`));
  if (name === 'activity') requestAnimationFrame(drawLossChart);
}

function makeElement(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function addCell(row, text, className = '') {
  const cell = makeElement('td', className, text);
  row.appendChild(cell);
  return cell;
}

function fillRows(id, rows, emptyText, columnCount) {
  const body = byId(id);
  body.replaceChildren();
  if (!rows.length) {
    const row = document.createElement('tr');
    const cell = makeElement('td', 'empty-cell', emptyText);
    cell.colSpan = columnCount;
    row.appendChild(cell);
    body.appendChild(row);
    return;
  }
  rows.forEach(row => body.appendChild(row));
}

function makeSummaryCard(label, content, note = '') {
  const card = makeElement('article', 'summary-card');
  card.append(makeElement('div', 'summary-label', label), makeElement('div', 'summary-value', content));
  if (note) card.appendChild(makeElement('div', 'summary-note', note));
  return card;
}

function formatPercent(value, digits = 2) {
  return Number.isFinite(Number(value)) ? `${(Number(value) * 100).toFixed(digits)}%` : 'N/A';
}

function formatMoney(value) {
  return Number.isFinite(Number(value))
    ? new Intl.NumberFormat(undefined, { style: 'currency', currency: 'USD' }).format(Number(value))
    : 'N/A';
}

function formatScore(value, digits = 4) {
  return Number.isFinite(Number(value)) ? Number(value).toFixed(digits) : 'N/A';
}

function renderReport(report) {
  byId('empty-state').hidden = true;
  byId('overview-results').hidden = false;
  byId('decision-date').textContent = report.decision_date;

  const portfolio = report.portfolio;
  const wf = report.walk_forward;
  const trainCoverage = report.sentiment_coverage.train;
  const coverage = trainCoverage.rows ? trainCoverage.scored / trainCoverage.rows : 0;
  const overlayDirection = wf?.overlay?.direction_accuracy;
  const cards = [
    makeSummaryCard('Decision date', report.decision_date, `${report.data.symbols.length} tickers`),
    makeSummaryCard('Walk-forward accuracy', overlayDirection === undefined ? 'N/A' : formatPercent(overlayDirection), wf ? `${wf.rows.toLocaleString()} held-out rows` : 'No valid folds'),
    makeSummaryCard('Sentiment scored', formatPercent(coverage), `${trainCoverage.scored}/${trainCoverage.rows} training rows`),
    makeSummaryCard('Planned trades', String(portfolio.trades.length), `Fees ${formatMoney(portfolio.total_fee)}`)
  ];
  byId('summary-cards').replaceChildren(...cards);

  const rankingRows = report.ranking.map(item => {
    const row = document.createElement('tr');
    addCell(row, item.symbol);
    addCell(row, formatPercent(item.predicted_return, 3), `numeric ${item.predicted_return >= 0 ? 'positive' : 'negative'}`);
    addCell(row, formatScore(item.sentiment, 3), `numeric ${item.sentiment > 0 ? 'positive' : item.sentiment < 0 ? 'negative' : ''}`);
    addCell(row, formatScore(item.score, 5), 'numeric');
    addCell(row, item.reason || 'No explanation available');
    return row;
  });
  fillRows('ranking-body', rankingRows, 'No ranked stocks returned.', 5);

  const snapshot = byId('portfolio-snapshot');
  snapshot.replaceChildren();
  [
    ['Target positions', String(Object.keys(portfolio.target).length)],
    ['Goal tolerance', `${formatScore(portfolio.tolerance, 2)}%`],
    ['Fees', formatMoney(portfolio.total_fee)],
    ['Cash remaining', formatMoney(portfolio.remaining_cash)]
  ].forEach(([label, text]) => snapshot.append(makeDetailRow(label, text)));
  byId('explanation').textContent = report.explanation || 'No explanation was generated.';

  const modelRows = report.model_comparison.map(item => {
    const row = document.createElement('tr');
    addCell(row, item.model);
    addCell(row, item.direction_accuracy, 'numeric');
    addCell(row, item.return_mse, 'numeric');
    return row;
  });
  fillRows('model-body', modelRows, 'No model comparison is available.', 3);

  byId('walk-forward-label').textContent = wf ? `${wf.folds} folds · ${wf.rows.toLocaleString()} rows` : 'Unavailable';
  const wfGrid = byId('walk-forward-grid');
  wfGrid.replaceChildren();
  if (wf) {
    [
      ['ANN baseline', wf.ann],
      ['Sentiment overlay', wf.overlay],
      ...(wf.sentiment_feature ? [['Learned sentiment', wf.sentiment_feature]] : [])
    ].forEach(([name, metrics]) => wfGrid.appendChild(makeMetricTile(name, metrics)));
    byId('walk-forward-note').textContent = (report.skipped_folds || []).join(' ');
  } else {
    wfGrid.appendChild(makeElement('p', 'help-text', 'No valid expanding folds were available for the selected date range.'));
    byId('walk-forward-note').textContent = (report.skipped_folds || []).join(' ');
  }
  const topPickRows = [
    ['ANN', report.test_top_pick_returns.ann],
    ['Sentiment overlay', report.test_top_pick_returns.overlay]
  ];
  const topPicks = byId('top-pick-returns');
  topPicks.replaceChildren(...topPickRows.map(([name, result]) => makeDetailRow(name, formatPercent(result, 4))));

  renderSentiment(report);
  renderTrades(report);
  setRunState('idle', `Completed ${report.data.price_rows.toLocaleString()} price rows across ${report.data.price_start} to ${report.data.price_end}.`);
}

function makeDetailRow(label, value) {
  const row = makeElement('div', 'detail-row');
  row.append(makeElement('span', '', label), makeElement('strong', '', value));
  return row;
}

function makeMetricTile(name, metrics) {
  const tile = makeElement('div', 'metric-tile');
  tile.appendChild(makeElement('h3', '', name));
  tile.appendChild(makeElement('div', 'metric-value', formatPercent(metrics.direction_accuracy)));
  tile.appendChild(makeElement('small', '', `MSE ${formatScore(metrics.return_mse, 6)} · top picks ${formatPercent(metrics.mean_top_pick_return, 4)}`));
  return tile;
}

function renderSentiment(report) {
  const coverage = report.sentiment_coverage;
  const splitNames = [['Train', coverage.train], ['Validation', coverage.validation], ['Test', coverage.test]];
  const rows = splitNames.map(([name, item]) => {
    const row = document.createElement('tr');
    addCell(row, name);
    addCell(row, `${item.scored}/${item.rows}`, 'numeric');
    addCell(row, formatPercent(item.rows ? item.scored / item.rows : 0), 'numeric');
    addCell(row, String(item.nonzero), 'numeric');
    addCell(row, String(item.distinct), 'numeric');
    return row;
  });
  fillRows('sentiment-body', rows, 'No sentiment coverage data.', 5);
  byId('sentiment-mode').textContent = report.sentiment_enabled ? 'Local Qwen enabled' : 'Neutral scores';
  byId('sentiment-warning').textContent =
    coverage.train.distinct > 1
      ? `Training sentiment varies; coverage is based on ${report.data.news_sampling || 'selected'} GDELT sampling.`
      : `Training scores have no variation; the ANN cannot learn a sentiment effect from this run. Sampling: ${report.data.news_sampling || 'selected'}.`;
}

function renderTrades(report) {
  const portfolio = report.portfolio;
  const summary = [
    makeSummaryCard('Trade count', String(portfolio.trades.length), 'A* minimum-trade plan'),
    makeSummaryCard('Total fees', formatMoney(portfolio.total_fee)),
    makeSummaryCard('Cash remaining', formatMoney(portfolio.remaining_cash)),
    makeSummaryCard('Goal tolerance', `${formatScore(portfolio.tolerance, 2)}%`)
  ];
  byId('trade-summary').replaceChildren(...summary);

  const symbols = Array.from(new Set([
    ...Object.keys(portfolio.target),
    ...Object.keys(portfolio.achieved)
  ])).sort();
  fillRows('holdings-body', symbols.map(symbol => {
    const row = document.createElement('tr');
    addCell(row, symbol);
    addCell(row, String(portfolio.target[symbol] ?? 0), 'numeric');
    addCell(row, String(portfolio.achieved[symbol] ?? 0), 'numeric');
    return row;
  }), 'No positions.', 3);

  fillRows('trades-body', portfolio.trades.map(trade => {
    const row = document.createElement('tr');
    addCell(row, trade.action, trade.action === 'BUY' ? 'positive' : 'negative');
    addCell(row, String(trade.shares), 'numeric');
    addCell(row, trade.symbol);
    addCell(row, formatMoney(trade.price), 'numeric');
    addCell(row, formatMoney(trade.fee), 'numeric');
    addCell(row, formatMoney(trade.cash), 'numeric');
    return row;
  }), 'No trades are needed for the selected goal.', 6);
}

function drawLossChart() {
  const canvas = byId('loss-chart');
  const rect = canvas.getBoundingClientRect();
  if (rect.width < 100 || rect.height < 80) return;
  const ratio = window.devicePixelRatio || 1;
  canvas.width = Math.floor(rect.width * ratio);
  canvas.height = Math.floor(rect.height * ratio);
  const ctx = canvas.getContext('2d');
  ctx.scale(ratio, ratio);
  const width = rect.width;
  const height = rect.height;
  const left = 44, right = width - 12, top = 17, bottom = height - 27;
  const points = Object.values(state.losses).flat();
  ctx.clearRect(0, 0, width, height);
  ctx.font = '10px Segoe UI, sans-serif';
  ctx.fillStyle = '#73848c';
  if (!points.length) {
    ctx.fillText('Waiting for training epochs…', left, height / 2);
    return;
  }
  const maxEpoch = Math.max(1, ...points.map(point => point.epoch));
  const maxLoss = Math.max(0.000001, ...points.flatMap(point => [point.train, point.validation])) * 1.08;
  [0, .5, 1].forEach(fraction => {
    const y = bottom - fraction * (bottom - top);
    ctx.strokeStyle = '#e5ecee';
    ctx.beginPath(); ctx.moveTo(left, y); ctx.lineTo(right, y); ctx.stroke();
    ctx.fillStyle = '#829198';
    ctx.fillText((fraction * maxLoss).toPrecision(2), 3, y + 3);
  });
  ctx.strokeStyle = '#ccd7db';
  ctx.beginPath(); ctx.moveTo(left, top); ctx.lineTo(left, bottom); ctx.lineTo(right, bottom); ctx.stroke();
  const colors = {
    'ANN zero sentiment': ['#167c73', '#75b9ad'],
    'ANN + sentiment': ['#bd7040', '#e0ad88']
  };
  let legendX = left;
  Object.entries(state.losses).forEach(([name, series]) => {
    const palette = colors[name] || ['#5b72a4', '#98a5c5'];
    [[0, palette[0], 'train'], [1, palette[1], 'validation']].forEach(([index, color, label]) => {
      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      ctx.beginPath();
      series.forEach((point, position) => {
        const x = left + ((point.epoch - 1) / Math.max(1, maxEpoch - 1)) * (right - left);
        const value = index === 0 ? point.train : point.validation;
        const y = bottom - (value / maxLoss) * (bottom - top);
        if (position === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      });
      ctx.stroke();
      ctx.fillStyle = color;
      ctx.fillRect(legendX, 2, 13, 3);
      ctx.fillText(`${name.replace('ANN ', '')} ${label}`, legendX + 17, 7);
      legendX += 140;
    });
  });
}

$$('.tab').forEach(button => button.addEventListener('click', () => switchView(button.dataset.view)));
byId('run-analysis').addEventListener('click', startAnalysis);
byId('download-prices').addEventListener('click', downloadPrices);
byId('download-news').addEventListener('click', downloadNews);
byId('prices-file').addEventListener('change', event => uploadCsv('prices', event.target));
byId('news-file').addEventListener('change', event => uploadCsv('news', event.target));
byId('gdelt-file').addEventListener('change', event => uploadCsv('gdelt', event.target));
byId('clear-activity').addEventListener('click', () => {
  state.logs = [];
  byId('activity-log').textContent = '';
  byId('activity-count').textContent = '0';
});
byId('reset-settings').addEventListener('click', () => location.reload());
window.addEventListener('resize', () => {
  if ($('.tab.active')?.dataset.view === 'activity') drawLossChart();
});

connect();

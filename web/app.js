/* MRT3 web console — plain JS, no dependencies.
   Talks to the local engine at /api/{status,devices,start,command,stop}. */
(() => {
  'use strict';

  /* ───────────────────────── constants ───────────────────────── */

  const ROLES = [
    { value: 'bass', label: 'Bass' },
    { value: 'drums', label: 'Drums' },
    { value: 'other', label: 'Other' },
    { value: 'bass+drums', label: 'Bass + drums' },
    { value: 'bass+other', label: 'Bass + other' },
    { value: 'drums+other', label: 'Drums + other' },
    { value: 'bass+drums+other', label: 'All three' }
  ];
  const ROLE_LABEL = Object.fromEntries(ROLES.map(r => [r.value, r.label]));
  const IDEAS = [
    'warm upright bass, lazy swing',
    'tight jazz drums, brushes',
    'dreamy analog synth pad',
    'lo-fi hip hop keys, dusty',
    'funky wah guitar, syncopated',
    'slow swampy blues'
  ];

  const MODE_TEXT = {
    idle: {
      pill: 'Not running', tone: 'idle', button: 'Start', busyLabel: '',
      note: 'Starting loads the model and opens your audio devices. First start can take a minute.'
    },
    loading: {
      pill: 'Warming up…', tone: 'loading', button: 'Stop', busyLabel: 'Starting…',
      note: 'Loading the model — the first start takes about a minute, later ones are quicker.'
    },
    running: {
      pill: 'Listening', tone: 'running', button: 'Stop', busyLabel: '',
      note: 'Listening now. Play something and the band answers.'
    },
    stopping: {
      pill: 'Stopping…', tone: 'loading', button: 'Start', busyLabel: 'Stopping…',
      note: 'Closing the audio stream…'
    },
    error: {
      pill: 'Something went wrong', tone: 'error', button: 'Start', busyLabel: '',
      note: 'Check the activity log below, then try again.'
    }
  };

  /* ───────────────────────── element refs ────────────────────── */

  const $ = (sel, root = document) => root.querySelector(sel);

  const ui = {
    statusPill: $('#statusPill'),
    statusLabel: $('#statusLabel'),

    inputDevice: $('#inputDevice'),
    outputDevice: $('#outputDevice'),
    refreshDevices: $('#refreshDevices'),
    mono: $('#mono'),

    roleChips: $('#roleChips'),
    prompt: $('#prompt'),
    promptIdeas: $('#promptIdeas'),

    mix: $('#mix'),
    mixValue: $('#mixValue'),
    offsetText: $('#offsetText'),
    offsetThumb: $('#offsetThumb'),
    offsetUp: $('#offsetUp'),
    offsetDown: $('#offsetDown'),
    offsetHint: $('#offsetHint'),

    transport: $('#transport'),
    mainButton: $('#mainButton'),
    mainButtonLabel: $('#mainButtonLabel'),
    transportNote: $('#transportNote'),
    transportSub: $('#transportSub'),
    actionError: $('#actionError'),

    statElapsed: $('#statElapsed'),
    statRole: $('#statRole'),
    statMix: $('#statMix'),

    liveBody: $('#liveBody'),
    livePrompt: $('#livePrompt'),
    sendPrompt: $('#sendPrompt'),
    liveRoleChips: $('#liveRoleChips'),
    liveOffsetText: $('#liveOffsetText'),
    liveOffsetThumb: $('#liveOffsetThumb'),
    liveOffsetUp: $('#liveOffsetUp'),
    liveOffsetDown: $('#liveOffsetDown'),
    liveLocked: $('#liveLocked'),

    consoleEl: $('#console'),
    logCount: $('#logCount'),
    copyLogs: $('#copyLogs'),
    toggleScroll: $('#toggleScroll'),

    mobileBar: $('#mobileBar'),
    mobileStatus: $('#mobileStatus'),
    mobileButton: $('#mobileButton'),

    toasts: $('#toasts'),
    tipbox: $('#tipbox')
  };

  /* ───────────────────────── app state ───────────────────────── */

  const state = {
    mode: 'idle',
    role: 'bass',
    offset: 0,
    busy: false,
    devicesLoaded: false,
    endpoints: { inputs: [], outputs: [] },
    logs: [],
    totalLogs: 0,
    logSig: '',
    domLines: 0,
    follow: true,
    polling: false,
    pollTimer: null,
    failures: 0,
    offlineToastShown: false,
    startedAt: null,
    elapsedTimer: null,
    settingsSig: '',
    pendingActionUntil: 0,
    mixDragging: false,
    lastError: ''
  };

  /* ───────────────────────── tiny helpers ────────────────────── */

  const clamp = (n, lo, hi) => Math.min(hi, Math.max(lo, n));

  function fmtOffset(ms) {
    if (ms === 0) return '0 ms';
    return (ms > 0 ? '+' : '−') + Math.abs(ms) + ' ms';
  }

  function fmtElapsed(ms) {
    const total = Math.max(0, Math.floor(ms / 1000));
    const h = Math.floor(total / 3600);
    const m = Math.floor((total % 3600) / 60);
    const s = total % 60;
    const pad = n => String(n).padStart(2, '0');
    return h > 0 ? `${h}:${pad(m)}:${pad(s)}` : `${m}:${pad(s)}`;
  }

  function errorText(err) {
    if (!err) return 'Unknown error';
    const msg = String(err.message || err);
    return msg.length > 260 ? msg.slice(0, 257) + '…' : msg;
  }

  /* "Could not start: Could not reach the engine." reads badly — drop the
     prefix when the message already explains itself. */
  function describe(prefix, err) {
    const msg = errorText(err);
    return /^(could not|cannot|can't|server|the server)/i.test(msg) ? msg : `${prefix} ${msg}`;
  }

  /* ───────────────────────── API ─────────────────────────────── */

  async function api(path, options = {}, timeout = 10000) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeout);
    try {
      const res = await fetch(path, {
        headers: { 'Content-Type': 'application/json', Accept: 'application/json' },
        signal: controller.signal,
        cache: 'no-store',
        ...options
      });
      const raw = await res.text();
      let body = null;
      if (raw) {
        try { body = JSON.parse(raw); } catch { body = raw; }
      }
      if (!res.ok) {
        let msg = typeof body === 'string' ? body.trim() : '';
        if (body && typeof body === 'object') {
          msg = body.error || body.message || body.detail || msg;
        }
        throw new Error(msg ? `${msg}` : `Server returned ${res.status}`);
      }
      return body;
    } catch (err) {
      if (err.name === 'AbortError') throw new Error('The server took too long to answer.');
      if (err instanceof TypeError) throw new Error('Could not reach the engine. Is MRT3 still running?');
      throw err;
    } finally {
      clearTimeout(timer);
    }
  }

  const getStatus = () => api('/api/status', {}, 6000);
  const getDevices = (refresh = false) => api('/api/devices' + (refresh ? '?refresh=1' : ''), {}, 12000);
  const postStart = payload => api('/api/start', { method: 'POST', body: JSON.stringify(payload) }, 30000);
  const postCommand = payload => api('/api/command', { method: 'POST', body: JSON.stringify(payload) }, 8000);
  const postStop = () => api('/api/stop', { method: 'POST', body: '{}' }, 15000);

  /* ───────────────────────── status polling ──────────────────── */

  function nextDelay() {
    if (document.hidden) return 4000;
    if (state.mode === 'running' || state.probing) return 180;
    if (state.busy || Date.now() < state.pendingActionUntil) return 700;
    if (state.mode === 'loading' || state.mode === 'stopping' || state.mode === 'running') return 1000;
    return 2500;
  }

  function schedulePoll(delay) {
    clearTimeout(state.pollTimer);
    state.pollTimer = setTimeout(pollStatus, delay == null ? nextDelay() : delay);
  }

  async function pollStatus() {
    if (state.polling) { schedulePoll(1200); return; }
    state.polling = true;
    try {
      const data = await getStatus();
      state.failures = 0;
      if (state.offlineToastShown) {
        state.offlineToastShown = false;
        toast('Reconnected to the engine.', 'ok');
      }
      ingestStatus(data);
    } catch (err) {
      state.failures += 1;
      if (state.failures >= 2) {
        setMode('error');
        ui.statusLabel.textContent = 'No connection';
        ui.statusPill.dataset.tone = 'error';
        ui.mobileBar.dataset.tone = 'error';
        ui.mobileStatus.textContent = 'No connection';
        if (!state.offlineToastShown) {
          state.offlineToastShown = true;
          showInlineError(describe('Lost contact with the engine.', err));
          toast('Lost contact with the engine. Check that MRT3 is still running.', 'error', 8000);
        }
      }
    } finally {
      state.polling = false;
      schedulePoll();
    }
  }

  function normalizeState(raw) {
    if (raw == null) return null;
    if (typeof raw === 'object') raw = raw.state ?? raw.phase ?? raw.status ?? raw.name ?? '';
    const s = String(raw).trim().toLowerCase().replace(/[\s-]+/g, '_');
    if (!s) return null;
    const exact = {
      idle: 'idle', ready: 'idle', stopped: 'idle', stop: 'idle', off: 'idle', disabled: 'idle',
      starting: 'loading', start: 'loading', loading: 'loading', warming: 'loading',
      warming_up: 'loading', initializing: 'loading', initialising: 'loading', preparing: 'loading',
      booting: 'loading', queued: 'loading',
      running: 'running', playing: 'running', live: 'running', streaming: 'running',
      stopping: 'stopping', finishing: 'stopping',
      error: 'error', failed: 'error', failure: 'error', crashed: 'error'
    };
    if (exact[s]) return exact[s];
    if (/stop|shut/.test(s)) return 'stopping';
    if (/start|load|warm|init|prepar|boot/.test(s)) return 'loading';
    if (/run|play|live|stream/.test(s)) return 'running';
    if (/error|fail|crash|panic/.test(s)) return 'error';
    if (/idle|ready|stopped/.test(s)) return 'idle';
    return null;
  }

  function ingestStatus(data) {
    if (!data) return;
    if (typeof data === 'string') { ingestLogs(data); return; }

    const rawState = data.state ?? data.phase ?? data.status;
    let next = normalizeState(rawState);
    if (!next && typeof data.running === 'boolean') next = data.running ? 'running' : 'idle';
    if (!next) next = state.mode === 'loading' || state.mode === 'stopping' ? state.mode : 'idle';

    // Don't let a stale poll undo a just-issued action for a moment.
    const justActed = Date.now() < state.pendingActionUntil;
    if (!(justActed && next === 'idle' && state.mode !== 'idle')) {
      if (next !== state.mode) setMode(next);
    }

    if (typeof data.error === 'string' && data.error.trim()) {
      showInlineError(data.error.trim());
      if (next !== 'error') setMode('error');
    } else if (typeof data.message === 'string' && next === 'error') {
      showInlineError(data.message);
    } else if (!justActed && state.mode !== 'error') {
      hideInlineError();
    }

    ingestLogs(data.logs ?? data.log ?? data.output);

    if (data.settings && typeof data.settings === 'object') applySettings(data.settings);

    const live = next === 'running';
    if (live || next === 'loading') player.pause();
    state.probing = !!data.probing;
    const level = (live || state.probing) && Number.isFinite(data.input_db) ? data.input_db : null;
    renderLevel(level);
    if (!state.gateSynced && Number.isFinite(data.gate_db)) {
      state.gateSynced = true;
      gateDb.value = String(clamp(data.gate_db, -60, -20));
      showGate();
    }
    let tone = 'idle', text = 'Press Start, wait for “Listening”, then play.';
    if (next === 'loading') { tone = 'warm'; text = 'Loading the model — about 20 seconds…'; }
    else if (live && data.gate_open) { tone = 'go'; text = 'Band is playing along.'; }
    else if (live) { tone = 'wait'; text = `Listening — play above ${gateDb.value} dB to bring the band in.`; }
    signalText.dataset.tone = tone;
    signalText.textContent = text;
    if (live) ui.statusLabel.textContent = data.gate_open ? 'Playing' : 'Listening';
    if (data.offset_ms != null && next === 'running') {
      const v = Number(data.offset_ms);
      if (Number.isFinite(v)) setOffsetLocal(clamp(v, -200, 400), { silent: true });
    }
  }

  /* ───────────────────────── settings sync ───────────────────── */

  const pick = (obj, ...keys) => {
    for (const k of keys) if (obj[k] !== undefined && obj[k] !== null) return obj[k];
    return undefined;
  };

  function applySettings(raw) {
    const s = {
      prompt: pick(raw, 'prompt', 'style', 'text'),
      role: pick(raw, 'role', 'band'),
      dry_wet: pick(raw, 'dry_wet', 'dryWet', 'mix'),
      offset_ms: pick(raw, 'offset_ms', 'offsetMs', 'offset'),
      mono: pick(raw, 'mono'),
      input_device: pick(raw, 'input_device', 'inputDevice', 'input'),
      output_device: pick(raw, 'output_device', 'outputDevice', 'output')
    };
    const sig = JSON.stringify(s);
    if (sig === state.settingsSig) return;
    state.settingsSig = sig;

    if (typeof s.prompt === 'string' && document.activeElement !== ui.prompt) {
      ui.prompt.value = s.prompt;
    }
    if (typeof s.role === 'string' && ROLE_LABEL[s.role]) {
      state.role = s.role;
      renderRoleSelection();
    }
    if (s.dry_wet !== undefined) {
      const n = Number(s.dry_wet);
      if (Number.isFinite(n) && !state.mixDragging) {
        const pct = clamp(Math.round(n <= 1 ? n * 100 : n), 0, 100);
        ui.mix.value = String(pct);
        renderMix();
      }
    }
    if (s.offset_ms !== undefined) {
      const n = Number(s.offset_ms);
      if (Number.isFinite(n)) setOffsetLocal(clamp(n, -200, 400), { silent: true });
    }
    if (typeof s.mono === 'boolean') ui.mono.checked = s.mono;
    if (typeof s.input_device === 'string' && s.input_device) {
      setSelectValue(ui.inputDevice, s.input_device);
    }
    if (typeof s.output_device === 'string' && s.output_device) {
      setSelectValue(ui.outputDevice, s.output_device);
    }
  }

  function setSelectValue(select, value) {
    const has = [...select.options].some(o => o.value === value);
    if (has) select.value = value;
  }

  /* ───────────────────────── devices ─────────────────────────── */

  function toOptions(list) {
    if (!Array.isArray(list)) return [];
    return list.map(item => {
      if (typeof item === 'string') return { value: item, label: item };
      if (!item || typeof item !== 'object') return null;
      const value = item.id ?? item.device ?? item.value ?? item.name ?? item.label;
      const label = item.label ?? item.description ?? item.desc ?? item.name ?? item.id;
      if (value == null) return null;
      return { value: String(value), label: String(label ?? value) };
    }).filter(Boolean);
  }

  function preferred(list) {
    return (list.find(d => /pipewire|default|system/i.test(d.value) || /pipewire|default|system/i.test(d.label)) || list[0]);
  }

  function renderDevices() {
    const fill = (select, list, emptyText) => {
      const previous = select.value;
      select.innerHTML = '';
      if (!list.length) {
        const opt = new Option(emptyText, '');
        opt.disabled = true;
        opt.selected = true;
        select.append(opt);
        return;
      }
      for (const d of list) select.append(new Option(d.label, d.value));
      const match = list.some(d => d.value === previous) ? previous : preferred(list).value;
      select.value = match;
    };
    fill(ui.inputDevice, state.endpoints.inputs, 'No inputs found');
    fill(ui.outputDevice, state.endpoints.outputs, 'No outputs found');
    const inputs = state.endpoints.inputs.length ? `${state.endpoints.inputs.length} ins` : '';
    const outputs = state.endpoints.outputs.length ? `${state.endpoints.outputs.length} outs` : '';
    ui.refreshDevices.title = ['Look for devices again', inputs, outputs].filter(Boolean).join(' · ');
  }

  async function loadDevices({ announce = false } = {}) {
    ui.refreshDevices.classList.add('is-spinning');
    ui.refreshDevices.disabled = true;
    try {
      const data = await getDevices(announce);
      const inputs = toOptions(data?.inputs ?? data?.input ?? []);
      const outputs = toOptions(data?.outputs ?? data?.output ?? []);
      state.endpoints = { inputs, outputs };
      state.devicesLoaded = true;
      state.system = data?.system || {};
      renderDevices();
      if (state.system.input_channels === 1 && !state.monoChosen && state.mode !== 'running') ui.mono.checked = true;
      renderRig(state.system);
      if (!inputs.length || !outputs.length) {
        toast('The engine reported no audio devices. Check what is plugged into the machine.', 'error', 7000);
      } else if (announce) {
        toast('Device list updated.', 'ok');
      }
    } catch (err) {
      state.devicesLoaded = false;
      for (const select of [ui.inputDevice, ui.outputDevice]) {
        if (select.options.length === 1 && select.options[0].text.includes('Loading')) {
          const opt = new Option('Could not load devices', '');
          opt.disabled = true; opt.selected = true;
          select.innerHTML = '';
          select.append(opt);
        }
      }
      if (announce) toast(describe('Could not refresh devices:', err), 'error', 7000);
      else showInlineError(describe('Could not read the device list.', err));
    } finally {
      ui.refreshDevices.classList.remove('is-spinning');
      ui.refreshDevices.disabled = false;
    }
  }

  /* ───────────────────────── role chips ──────────────────────── */

  function buildChips(container, onClick, extraClass = '') {
    container.innerHTML = '';
    for (const role of ROLES) {
      const chip = document.createElement('button');
      chip.type = 'button';
      chip.className = 'chip ' + extraClass;
      chip.dataset.role = role.value;
      chip.setAttribute('role', 'radio');
      chip.setAttribute('aria-checked', 'false');
      chip.textContent = role.label;
      chip.addEventListener('click', () => onClick(role.value, chip));
      container.append(chip);
    }
  }

  function renderRoleSelection() {
    for (const container of [ui.roleChips, ui.liveRoleChips]) {
      for (const chip of container.querySelectorAll('.chip')) {
        chip.setAttribute('aria-checked', chip.dataset.role === state.role ? 'true' : 'false');
      }
    }
    ui.statRole.textContent = ROLE_LABEL[state.role] || state.role;
  }

  function chooseSetupRole(value) {
    state.role = value;
    renderRoleSelection();
  }

  async function chooseLiveRole(value) {
    if (state.mode !== 'running') return;
    const previous = state.role;
    state.role = value;
    renderRoleSelection();
    try {
      await postCommand({ command: 'role', value });
      toast(`Band switched to ${ROLE_LABEL[value].toLowerCase()}.`, 'ok', 2600);
    } catch (err) {
      state.role = previous;
      renderRoleSelection();
      toast(describe('Could not switch the band:', err), 'error');
    }
  }

  /* ───────────────────────── mix + offset ────────────────────── */

  function renderMix() {
    const pct = Number(ui.mix.value);
    ui.mixValue.textContent = pct + '%';
    ui.statMix.textContent = pct + '%';
    ui.mix.style.setProperty('--fill', pct + '%');
  }

  function setOffsetLocal(value, { silent = false } = {}) {
    state.offset = clamp(Math.round(value / 5) * 5, -200, 400);
    const pos = ((state.offset + 200) / 600) * 100;
    ui.offsetText.textContent = fmtOffset(state.offset);
    ui.liveOffsetText.textContent = fmtOffset(state.offset);
    ui.offsetThumb.style.left = pos + '%';
    ui.liveOffsetThumb.style.left = pos + '%';
    ui.offsetDown.disabled = state.mode === 'running' ? false : state.offset <= -200;
    ui.offsetDown.setAttribute('aria-disabled', ui.offsetDown.disabled ? 'true' : 'false');
    ui.offsetUp.disabled = state.mode === 'running' ? false : state.offset >= 400;
    ui.offsetUp.setAttribute('aria-disabled', ui.offsetUp.disabled ? 'true' : 'false');
    if (!silent) {
      ui.offsetHint.textContent = state.offset === 0
        ? 'Each tap moves 5 ms · range −200 to +400 ms'
        : state.offset > 0
          ? `Band pushed ${state.offset} ms later`
          : `Band pulled ${Math.abs(state.offset)} ms earlier`;
    }
  }

  function nudgeOffset(delta) {
    setOffsetLocal(state.offset + delta);
  }

  async function nudgeOffsetLive(delta) {
    if (state.mode !== 'running') return;
    const previous = state.offset;
    setOffsetLocal(state.offset + delta, { silent: true });
    try {
      await postCommand({ command: 'offset', value: delta > 0 ? '+' : '-' });
      ui.offsetHint.textContent = `Band at ${fmtOffset(state.offset)}`;
    } catch (err) {
      setOffsetLocal(previous, { silent: true });
      toast(describe('Could not change the timing:', err), 'error');
    }
  }

  /* ───────────────────────── logs ────────────────────────────── */

  function normalizeLogs(raw) {
    if (raw == null) return [];
    if (typeof raw === 'string') return raw.split(/\r?\n/).filter(l => l.length);
    if (!Array.isArray(raw)) return [];
    return raw.map(item => {
      if (typeof item === 'string') return item.replace(/\s+$/, '');
      if (item && typeof item === 'object') {
        const text = item.line ?? item.message ?? item.text ?? item.msg ?? item.output;
        if (text == null) return '';
        const ts = item.time ?? item.ts ?? item.timestamp;
        return ts ? `${shortTime(ts)}  ${text}` : String(text);
      }
      return String(item);
    }).filter(Boolean);
  }

  function shortTime(ts) {
    if (typeof ts === 'number') {
      const d = new Date(ts < 1e12 ? ts * 1000 : ts);
      return d.toLocaleTimeString([], { hour12: false });
    }
    const m = String(ts).match(/(\d{2}:\d{2}:\d{2})/);
    return m ? m[1] : String(ts);
  }

  function lineClass(text) {
    if (/\b(error|failed|failure|panic|fatal)\b/i.test(text)) return 'is-error';
    if (/\b(warn|warning|dropped|underrun|retry)\b/i.test(text)) return 'is-warn';
    if (/\b(running|started|ready|done|complete)\b/i.test(text)) return 'is-ok';
    return '';
  }

  function appendLogLines(lines) {
    if (!lines.length) return;
    const nearBottom = ui.consoleEl.scrollTop + ui.consoleEl.clientHeight >= ui.consoleEl.scrollHeight - 48;
    const empty = ui.consoleEl.querySelector('.console-empty');
    if (empty) empty.remove();

    const frag = document.createDocumentFragment();
    for (const text of lines) {
      const div = document.createElement('div');
      div.className = 'line' + (lineClass(text) ? ' ' + lineClass(text) : '');
      div.textContent = text;
      frag.append(div);
    }
    ui.consoleEl.append(frag);
    state.domLines += lines.length;

    while (ui.consoleEl.children.length > 900) ui.consoleEl.firstElementChild.remove();

    if (state.follow && nearBottom) ui.consoleEl.scrollTop = ui.consoleEl.scrollHeight;
  }

  function setLogCount(n) {
    ui.logCount.textContent = `${n} ${n === 1 ? 'line' : 'lines'}`;
    ui.logCount.title = `${n} log ${n === 1 ? 'line' : 'lines'}`;
  }

  function ingestLogs(raw) {
    const lines = normalizeLogs(raw);
    if (!lines.length) return;
    const prev = state.logs;

    // unchanged?
    if (lines.length === prev.length && lines[0] === prev[0] && lines[lines.length - 1] === prev[prev.length - 1]) {
      state.totalLogs = lines.length;
      setLogCount(lines.length);
      return;
    }

    let common = 0;
    while (common < prev.length && common < lines.length && prev[common] === lines[common]) common++;

    if (common === 0 || lines.length < prev.length) {
      // the engine restarted or rotated its buffer — rebuild rather than append
      ui.consoleEl.innerHTML = '';
      state.domLines = 0;
      appendLogLines(lines);
    } else if (common < lines.length) {
      appendLogLines(lines.slice(common));
    }

    state.logs = lines.slice(-2000);
    state.totalLogs = lines.length;
    setLogCount(state.logs.length);
    if (state.logs.length > lines.length) {
      // we trimmed memory; trim the DOM only if it grew unreasonably
      while (ui.consoleEl.children.length > 900) ui.consoleEl.firstElementChild.remove();
    }
  }

  async function copyLogs() {
    const text = state.logs.join('\n');
    if (!text) { toast('No log lines yet.'); return; }
    try {
      await navigator.clipboard.writeText(text);
      toast('Activity copied to the clipboard.', 'ok');
    } catch {
      const area = document.createElement('textarea');
      area.value = text;
      area.style.position = 'fixed';
      area.style.opacity = '0';
      document.body.append(area);
      area.select();
      try { document.execCommand('copy'); toast('Activity copied to the clipboard.', 'ok'); }
      catch { toast('Could not copy — select the text manually.', 'error'); }
      area.remove();
    }
  }

  /* ───────────────────────── mode + transport ────────────────── */

  function setMode(mode) {
    if (!MODE_TEXT[mode]) mode = 'idle';
    state.mode = mode;

    const info = MODE_TEXT[mode];
    ui.statusPill.dataset.tone = info.tone;
    ui.statusLabel.textContent = info.pill;
    ui.mobileBar.dataset.tone = info.tone;
    ui.mobileStatus.textContent = info.pill;

    if (mode === 'running') {
      if (!state.startedAt) state.startedAt = Date.now();
      startClock();
    } else if (mode === 'idle' || mode === 'error') {
      state.startedAt = null;
      stopClock();
    }

    renderTransport();
  }

  const list = document.getElementById('takeList');
  const player = document.getElementById('replay');
  const saveLink = document.getElementById('downloadTake');
  function selectTake() {
    player.src = saveLink.href = '/takes/' + encodeURIComponent(list.value);
    saveLink.download = list.value;
  }
  list.addEventListener('change', selectTake);
  async function refreshTakes() {
    try {
      const {files} = await api('/api/takes');
      if (!files.length || list.options[0]?.value === files[0]) return;
      list.replaceChildren(...files.map(name => new Option(name.replace(/^band-(....)(..)(..)-(..)(..)(..)-.*/, '$1-$2-$3  $4:$5:$6') + (name.endsWith('demo.wav') ? ' · Demo' : ''), name)));
      document.getElementById('takes').hidden = false;
      document.getElementById('takeCount').textContent = String(files.length);
      selectTake();
    } catch (err) { console.warn('Cannot load recordings', err); }
  }
  refreshTakes();
  setInterval(refreshTakes, 3000);

  const gateDb = document.getElementById('gateDb');
  const micTest = document.getElementById('micTest');
  const micTestLabel = document.getElementById('micTestLabel');
  const micResult = document.getElementById('micResult');
  const signalText = document.getElementById('signalText');
  const levelFill = document.getElementById('levelFill');
  const levelGate = document.getElementById('levelGate');
  const levelRoom = document.getElementById('levelRoom');
  const levelReadout = document.getElementById('levelReadout');
  const pct = db => clamp((db + 80) / 80 * 100, 0, 100);
  function showGate() {
    document.getElementById('gateValue').textContent = `${gateDb.value.replace('-', '−')} dB`;
    levelGate.style.left = pct(Number(gateDb.value)) + '%';
  }
  function renderLevel(db) {
    if (db === null) {
      levelFill.style.width = '0%';
      levelFill.dataset.over = 'false';
      levelReadout.textContent = state.probing ? 'listening…' : '—';
      return;
    }
    levelFill.style.width = pct(db) + '%';
    levelFill.dataset.over = String(db >= Number(gateDb.value));
    levelReadout.textContent = `${String(db).replace('-', '−')} dB`;
  }
  function setResult(tone, text) { micResult.dataset.tone = tone; micResult.textContent = text; }
  const fmt = n => `${String(Math.round(n)).replace('-', '−')} dB`;
  gateDb.addEventListener('input', showGate);
  showGate();
  micTest.addEventListener('click', async () => {
    if (state.busy || state.mode === 'running' || state.mode === 'loading') return;
    player.pause();
    state.busy = true; state.probing = true; renderTransport();
    micTest.dataset.busy = 'true';
    const steps = [
      [0, 'quiet', 'Stay quiet…', 'Recording the room — stay quiet for 2 seconds.'],
      [2000, 'wait', 'Play now…', 'Now play or talk for 4 seconds.'],
      [6200, 'warm', 'Playing back…', 'Playing back what MRT3 heard on your headphones.']
    ];
    const timers = steps.map(([ms, tone, label, text]) => setTimeout(() => { micTestLabel.textContent = label; setResult(tone, text); }, ms));
    schedulePoll(150);
    try {
      const r = await api('/api/mic-test', { method: 'POST', body: JSON.stringify({
        input_device: ui.inputDevice.value, output_device: ui.outputDevice.value, mono: ui.mono.checked, replay: true }) }, 22000);
      levelRoom.hidden = false;
      levelRoom.style.left = pct(r.noise) + '%';
      const facts = `Room ${fmt(r.noise)}, your sound ${fmt(r.sustained)}.`;
      if (r.peak <= -95) {
        setResult('bad', 'Silence — no signal at all. Check the headset mute switch, then the mic chosen in step 1.');
      } else if (r.sustained < r.noise + 8 || r.sustained < -58) {
        setResult('bad', `${facts} Your sound was barely louder than the room. Move the mic closer or play louder, then test again.`);
      } else {
        gateDb.value = String(Math.round(Math.max(-60, Math.min(-30, r.sustained - 3, Math.max(-46, r.noise + 9)))));
        showGate();
        setResult('good', `${facts} Mic works. Start level set to ${fmt(Number(gateDb.value))}. Press Start.`);
      }
    } catch (e) {
      setResult('bad', e.message);
    } finally {
      timers.forEach(clearTimeout);
      micTestLabel.textContent = 'Test mic & play it back';
      delete micTest.dataset.busy;
      state.busy = false; state.probing = false;
      renderLevel(null); renderTransport(); schedulePoll(300);
    }
  });

  function renderRig(system) {
    const tidy = s => s.replace(/\s+with microphone/i, '').replace(/\s+(Mono|Analog Stereo|Digital Stereo.*|Stereo)$/i, '');
    const name = (sel, sys, fallback) => {
      const chosen = sel.value;
      if (/^(pipewire|default|pulse)$/i.test(chosen) && sys) return tidy(sys);
      return sel.selectedOptions[0]?.textContent || fallback;
    };
    const ch = system?.input_channels;
    document.getElementById('rigInput').textContent = name(ui.inputDevice, system?.input, 'Not selected') + (ch === 1 ? ' · mono' : '');
    document.getElementById('rigOutput').textContent = name(ui.outputDevice, system?.output, 'Not selected');
    document.getElementById('rigInput').title = system?.input || '';
    document.getElementById('rigOutput').title = system?.output || '';
  }

  function renderTransport() {
    const mode = state.mode;
    const info = MODE_TEXT[mode] || MODE_TEXT.idle;
    const isRunning = mode === 'running';
    const showStop = isRunning || mode === 'loading';
    const busyLabel = info.busyLabel;

    ui.mainButton.dataset.mode = showStop ? 'stop' : 'start';
    micTest.disabled = gateDb.disabled = document.getElementById('saveBand').disabled = showStop || state.busy;
    ui.mobileButton.dataset.mode = showStop ? 'stop' : 'start';
    ui.mainButtonLabel.textContent = state.busy || busyLabel ? (busyLabel || (showStop ? 'Stopping…' : 'Starting…')) : (showStop ? 'Stop' : 'Start');
    ui.mobileButton.querySelector('.mobile-label').textContent = state.busy || busyLabel
      ? (busyLabel || '…')
      : (showStop ? 'Stop' : 'Start');

    ui.mainButton.classList.toggle('is-busy', state.busy || !!busyLabel);
    ui.mobileBar.classList.toggle('is-busy', state.busy || !!busyLabel);
    ui.mainButton.disabled = state.busy;
    ui.mobileButton.disabled = state.busy;

    ui.transportNote.textContent = info.note;
    ui.transportNote.classList.toggle('is-warm', mode === 'loading' || mode === 'stopping');

    const live = isRunning && !state.busy;
    ui.liveBody.setAttribute('aria-disabled', live ? 'false' : 'true');
    ui.livePrompt.disabled = !live;
    ui.sendPrompt.disabled = !live || !ui.livePrompt.value.trim();
    ui.liveOffsetDown.disabled = !live;
    ui.liveOffsetUp.disabled = !live;
    for (const chip of ui.liveRoleChips.querySelectorAll('.chip')) chip.disabled = !live;

    ui.offsetDown.disabled = isRunning ? false : state.offset <= -200;
    ui.offsetUp.disabled = isRunning ? false : state.offset >= 400;
    ui.mix.disabled = isRunning;
    ui.mono.disabled = isRunning;
    ui.inputDevice.disabled = isRunning;
    ui.outputDevice.disabled = isRunning;
    ui.prompt.readOnly = isRunning;
    ui.transportSub.textContent = isRunning
      ? 'The band starts when the input stays above the start level for 120 ms within 200 ms.'
      : 'The model warms up once, then listens and answers.';
  }

  function startClock() {
    if (state.elapsedTimer) return;
    updateClock();
    state.elapsedTimer = setInterval(updateClock, 500);
  }

  function stopClock() {
    if (state.elapsedTimer) clearInterval(state.elapsedTimer);
    state.elapsedTimer = null;
    ui.statElapsed.textContent = '0:00';
    ui.statElapsed.title = '';
  }

  function updateClock() {
    if (!state.startedAt) return;
    ui.statElapsed.textContent = fmtElapsed(Date.now() - state.startedAt);
  }

  function showInlineError(message) {
    state.lastError = message;
    ui.actionError.textContent = message;
    ui.actionError.hidden = false;
  }

  function hideInlineError() {
    if (ui.actionError.hidden) return;
    ui.actionError.hidden = true;
    ui.actionError.textContent = '';
    state.lastError = '';
  }

  /* ───────────────────────── start / stop ────────────────────── */

  function validateStart() {
    if (!ui.prompt.value.trim()) {
      toast('Describe the sound first — a few words is plenty.', 'error');
      ui.prompt.scrollIntoView({ block: 'center', behavior: 'smooth' });
      ui.prompt.focus({ preventScroll: true });
      return false;
    }
    if (state.devicesLoaded && (!ui.inputDevice.value || !ui.outputDevice.value)) {
      toast('Pick both an input and an output device.', 'error');
      ui.inputDevice.closest('.card').scrollIntoView({ block: 'start', behavior: 'smooth' });
      return false;
    }
    return true;
  }

  async function startEngine() {
    if (state.busy) return;
    if (!validateStart()) return;

    state.busy = true;
    ui.mainButton.classList.add('is-busy');
    ui.mobileBar.classList.add('is-busy');
    hideInlineError();
    renderTransport();

    const payload = {
      prompt: ui.prompt.value.trim(),
      role: state.role,
      input_device: ui.inputDevice.value,
      output_device: ui.outputDevice.value,
      mono: ui.mono.checked,
      dry_wet: Number(ui.mix.value) / 100,
      offset_ms: state.offset
    };

    state.pendingActionUntil = Date.now() + 2500;
    try {
      const data = await postStart({...payload, gate_db:Number(gateDb.value), record: document.getElementById('saveBand').checked});
      setMode(normalizeState(data?.state) || 'loading');
      if (data && typeof data === 'object') {
        if (Array.isArray(data.logs)) ingestLogs(data.logs);
        if (data.settings) applySettings(data.settings);
        if (typeof data.error === 'string' && data.error) showInlineError(data.error);
      }
      ui.transportNote.textContent = 'Model is loading — keep the headphones on, this can take a minute.';
      ui.transportNote.classList.add('is-warm');
    } catch (err) {
      showInlineError(describe('Could not start:', err));
      toast(describe('Could not start the band.', err), 'error', 7000);
      setMode('idle');
    } finally {
      state.busy = false;
      state.pendingActionUntil = Date.now() + 1200;
      renderTransport();
      schedulePoll(500);
    }
  }

  async function stopEngine() {
    if (state.busy) return;
    state.busy = true;
    ui.mainButton.classList.add('is-busy');
    ui.mobileBar.classList.add('is-busy');
    renderTransport();
    try {
      await postStop();
      setMode('idle');
      toast('Stopped.', 'ok', 2500);
    } catch (err) {
      showInlineError(describe('Could not stop cleanly:', err));
      toast(describe('Could not stop:', err), 'error');
    } finally {
      state.busy = false;
      state.pendingActionUntil = Date.now() + 1200;
      renderTransport();
      schedulePoll(600);
    }
  }

  function toggleTransport() {
    player.pause();
    if (state.busy) return;
    if (state.mode === 'running' || state.mode === 'loading') stopEngine();
    else startEngine();
  }

  /* ───────────────────────── live command ────────────────────── */

  async function sendLivePrompt() {
    const value = ui.livePrompt.value.trim();
    if (!value || state.mode !== 'running') return;
    ui.sendPrompt.disabled = true;
    ui.sendPrompt.dataset.busy = 'true';
    try {
      await postCommand({ command: 'prompt', value });
      toast('New direction sent to the band.', 'ok', 3200);
      ui.livePrompt.value = '';
    } catch (err) {
      toast(describe('Could not send that:', err), 'error');
    } finally {
      ui.sendPrompt.dataset.busy = '';
      renderTransport();
    }
  }

  /* ───────────────────────── toasts ──────────────────────────── */

  function toast(message, kind = 'info', ttl = 5000) {
    const node = document.createElement('div');
    node.className = 'toast' + (kind === 'error' ? ' is-error' : kind === 'ok' ? ' is-ok' : '');
    const mark = document.createElement('span');
    mark.className = 'toast-mark';
    mark.textContent = kind === 'error' ? '!' : kind === 'ok' ? '✓' : 'i';
    const body = document.createElement('span');
    body.textContent = message;
    node.append(mark, body);
    ui.toasts.append(node);
    while (ui.toasts.children.length > 3) ui.toasts.firstElementChild.remove();

    const remove = () => {
      node.classList.add('is-leaving');
      setTimeout(() => node.remove(), 220);
    };
    const timer = setTimeout(remove, ttl);
    node.addEventListener('click', () => { clearTimeout(timer); remove(); });
  }

  /* ───────────────────────── tips ────────────────────────────── */

  let tipTarget = null;

  function closeTip() {
    if (!tipTarget) return;
    tipTarget.setAttribute('aria-expanded', 'false');
    tipTarget = null;
    ui.tipbox.hidden = true;
  }

  function openTip(button) {
    if (tipTarget === button) { closeTip(); return; }
    closeTip();
    tipTarget = button;
    button.setAttribute('aria-expanded', 'true');
    ui.tipbox.textContent = button.dataset.tip || '';
    ui.tipbox.hidden = false;

    const rect = button.getBoundingClientRect();
    const box = ui.tipbox.getBoundingClientRect();
    const margin = 12;
    let left = rect.left + rect.width / 2 - box.width / 2;
    left = clamp(left, margin, window.innerWidth - box.width - margin);
    let top = rect.bottom + 8 + window.scrollY;
    if (rect.bottom + box.height + 16 > window.innerHeight) {
      top = rect.top - box.height - 8 + window.scrollY;
    }
    ui.tipbox.style.left = left + 'px';
    ui.tipbox.style.top = top + 'px';
  }

  /* ───────────────────────── wiring ──────────────────────────── */

  function buildUi() {
    buildChips(ui.roleChips, value => chooseSetupRole(value));
    buildChips(ui.liveRoleChips, value => chooseLiveRole(value));
    renderRoleSelection();

    ui.promptIdeas.innerHTML = '';
    for (const idea of IDEAS) {
      const chip = document.createElement('button');
      chip.type = 'button';
      chip.className = 'chip';
      chip.textContent = idea;
      chip.addEventListener('click', () => {
        ui.prompt.value = idea;
        ui.prompt.focus();
        ui.prompt.setSelectionRange(idea.length, idea.length);
      });
      ui.promptIdeas.append(chip);
    }

    renderMix();
    setOffsetLocal(0, { silent: true });
    renderTransport();
    setMode('idle');
  }

  function wireEvents() {
    ui.mainButton.addEventListener('click', toggleTransport);
    ui.mobileButton.addEventListener('click', toggleTransport);

    ui.refreshDevices.addEventListener('click', () => loadDevices({ announce: true }));

    ui.inputDevice.addEventListener('change', () => renderRig(state.system));
    ui.outputDevice.addEventListener('change', () => renderRig(state.system));
    ui.mono.addEventListener('change', () => { state.monoChosen = true; });
    ui.mix.addEventListener('input', () => { state.mixDragging = true; renderMix(); });
    ui.mix.addEventListener('change', () => { state.mixDragging = false; renderMix(); });

    ui.offsetUp.addEventListener('click', () => nudgeOffset(5));
    ui.offsetDown.addEventListener('click', () => nudgeOffset(-5));
    ui.liveOffsetUp.addEventListener('click', () => nudgeOffsetLive(5));
    ui.liveOffsetDown.addEventListener('click', () => nudgeOffsetLive(-5));

    ui.prompt.addEventListener('input', () => { hideInlineError(); });

    ui.livePrompt.addEventListener('input', () => {
      ui.sendPrompt.disabled = state.mode !== 'running' || !ui.livePrompt.value.trim();
    });
    ui.livePrompt.addEventListener('keydown', e => {
      if (e.key === 'Enter') { e.preventDefault(); sendLivePrompt(); }
    });
    ui.sendPrompt.addEventListener('click', sendLivePrompt);

    ui.copyLogs.addEventListener('click', copyLogs);
    ui.toggleScroll.addEventListener('click', () => {
      state.follow = !state.follow;
      ui.toggleScroll.setAttribute('aria-pressed', state.follow ? 'true' : 'false');
      if (state.follow) ui.consoleEl.scrollTop = ui.consoleEl.scrollHeight;
    });
    ui.consoleEl.addEventListener('scroll', () => {
      if (!state.follow) return;
      // stop following if the reader scrolls away from the tail
      const atBottom = ui.consoleEl.scrollTop + ui.consoleEl.clientHeight >= ui.consoleEl.scrollHeight - 64;
      if (!atBottom) {
        state.follow = false;
        ui.toggleScroll.setAttribute('aria-pressed', 'false');
      }
    });

    document.addEventListener('click', e => {
      const tip = e.target.closest('.tip');
      if (tip) { e.preventDefault(); openTip(tip); return; }
      if (!ui.tipbox.hidden && !e.target.closest('#tipbox')) closeTip();
    });
    document.addEventListener('keydown', e => {
      if (e.key === 'Escape') closeTip();
    });
    window.addEventListener('resize', closeTip);
    window.addEventListener('scroll', closeTip, { passive: true });

    document.addEventListener('visibilitychange', () => {
      if (!document.hidden) schedulePoll(200);
    });

    window.addEventListener('beforeunload', () => clearTimeout(state.pollTimer));
  }

  async function boot() {
    buildUi();
    wireEvents();
    // status and devices in parallel; failures surface inline and via toasts
    await Promise.allSettled([pollStatus(), loadDevices()]);
    schedulePoll(1200);
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', boot);
  } else {
    boot();
  }
})();
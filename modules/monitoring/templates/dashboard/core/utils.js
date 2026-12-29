function getHwIconAndLabel(unitId) {
    if (!unitId) return { icon: 'hourglass_empty', label: 'Queued' };
    const uid = unitId.toString().toLowerCase();
    const prefixMatch = _resolveHwPrefixMatch(uid, unitId);
    if (prefixMatch) {
        return prefixMatch;
    }
    if (uid === 'cpu') {
        return { icon: 'settings_input_component', label: 'Host CPU' };
    }
    return { icon: 'memory', label: unitId };
}

function _resolveHwPrefixMatch(uid, unitId) {
    const mapping = [
        ['cuda', 'rocket_launch', 'NVIDIA GPU'],
        ['npu', 'psychology_alt', 'Intel NPU'],
        ['gpu', 'developer_board', 'Intel GPU'],
        ['amd', 'bolt', 'AMD GPU']
    ];
    const match = mapping.find(([prefix]) => uid.startsWith(prefix));
    if (!match) {
        return null;
    }
    const [family, icon, label] = match;
    if (_shouldAppendHardwareSlot(family) && _isConcreteHardwareSlotId(unitId)) {
        return { icon: icon, label: `${label} (${unitId})` };
    }
    return { icon: icon, label: label };
}

function _isConcreteHardwareSlotId(unitId) {
    const token = String(unitId || '').toUpperCase();
    return /[.:]\d+$/.test(token);
}

function _shouldAppendHardwareSlot(family) {
    return _countHardwareUnitsByFamily(family) > 1;
}

function _countHardwareUnitsByFamily(family) {
    const data = _statusDataForHardwareLabeling();
    const units = (data && Array.isArray(data.hardware_units)) ? data.hardware_units : [];
    return units.filter((unit) => _normalizeHardwareFamily(unit) === family).length;
}

function _statusDataForHardwareLabeling() {
    if (typeof lastStatusData !== 'undefined' && lastStatusData) {
        return lastStatusData;
    }
    if (globalThis?.lastStatusData) {
        return globalThis.lastStatusData;
    }
    return null;
}

const _HARDWARE_FAMILY_PREFIXES = ['cuda', 'npu', 'gpu', 'amd'];

function _normalizeHardwareFamily(unit) {
    const source = String((unit && (unit.id || unit.type)) || '').toLowerCase();
    const family = _HARDWARE_FAMILY_PREFIXES.find((prefix) => source.startsWith(prefix));
    return family || source;
}

let dashboardApiKey = '';
let dashboardAdminApiKey = '';

function _readKeyFromInput(inputId) {
    const input = document.getElementById(inputId);
    return input ? String(input.value || '') : '';
}

function _getSessionApiKey() {
    return _readKeyFromInput('api-key-input') || dashboardApiKey;
}

function _getSessionAdminApiKey() {
    return _readKeyFromInput('admin-api-key-input') || dashboardAdminApiKey || _getSessionApiKey();
}

function persistDashboardApiKeys() {
    dashboardApiKey = _readKeyFromInput('api-key-input');
    dashboardAdminApiKey = _readKeyFromInput('admin-api-key-input');
}

function loadDashboardApiKeys() {
    const apiInput = document.getElementById('api-key-input');
    const adminInput = document.getElementById('admin-api-key-input');
    if (apiInput && dashboardApiKey) {
        apiInput.value = dashboardApiKey;
    }
    if (adminInput && dashboardAdminApiKey) {
        adminInput.value = dashboardAdminApiKey;
    }
}

function getAuthHeaders(contentType, admin) {
    const headers = { 'X-Requested-With': 'XMLHttpRequest' };
    if (contentType) {
        headers['Content-Type'] = contentType;
    }
    const apiKey = admin ? _getSessionAdminApiKey() : _getSessionApiKey();
    if (apiKey) {
        headers['X-API-Key'] = apiKey;
    }
    return headers;
}

// The keys the server last refused. The first one is asked for: the admin calls send the API key when no admin key is typed.
const refusedKeys = { 'API Key': false, 'Admin API Key': false };

function refusedKey() {
    return Object.keys(refusedKeys).find((name) => refusedKeys[name]);
}

function noteKeyAnswer(key, response) {
    refusedKeys[key] = response.status === 401;
    const refused = refusedKey();
    const notice = document.getElementById('key-notice');
    if (notice) {
        notice.style.display = refused ? 'flex' : 'none';
        document.getElementById('key-notice-name').textContent = refused || '';
    }
}

// A 403 has nothing to do with the keys typed here. The server's own words say what to set.
async function noteRefusal(response) {
    const notice = document.getElementById('refusal-notice');
    if (notice) {
        notice.textContent = response.status === 403 ? (await response.clone().json().catch(() => ({}))).error || '' : '';
        notice.style.display = notice.textContent ? 'block' : 'none';
    }
}

async function _fetchWithKey(url, key, headers) {
    const response = await fetch(url, { headers });
    noteKeyAnswer(key, response);
    if (!response.ok) {
        throw new Error((await response.json()).error);
    }
    return response;
}

// A button and not a link: a link can't carry the key, also not when it opens in a new tab.
async function downloadLogs() {
    try {
        const response = await _fetchWithKey('/logs/download', 'Admin API Key', getAuthHeaders(null, true));
        saveBlob(await response.blob(), 'whisper_pro.log');
    } catch (e) { alert('Could not download the logs: ' + e.message); }
}

// Without API_KEY the link just opens. With it, the page is fetched with the key and written into a new tab,
// which asks this one for the key: it stays in this page's memory only.
async function openAnalytics(event) {
    const headers = { ...getAuthHeaders(), Accept: 'text/html' };
    if (!headers['X-API-Key'] && !refusedKeys['API Key']) {
        return;
    }
    event.preventDefault();
    const tab = window.open('', '_blank'); // before any await, or the browser is likely to block it
    if (!tab) {
        alert('The browser blocked the analytics tab. Allow pop-ups for this page.');
        return;
    }
    try {
        const response = await _fetchWithKey('/analytics', 'API Key', headers);
        tab.document.write(await response.text());
        tab.document.close();
    } catch (e) {
        tab.close();
        alert('Could not open the analytics: ' + e.message);
    }
}

function escapeHtml(text) {
    if (!text) return "";
    return text.toString()
        .replaceAll("&", "&amp;")
        .replaceAll("<", "&lt;")
        .replaceAll(">", "&gt;")
        .replaceAll('"', "&quot;")
        .replaceAll("'", "&#039;");
}

function downloadSrt(filename, content) {
    saveBlob(new Blob([content], { type: 'text/plain' }), filename.replace(/\.[^/.]+$/, "") + ".srt");
}

function saveBlob(blob, name) {
    const url = window.URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.style.display = 'none';
    a.href = url;
    a.download = name;
    document.body.appendChild(a);
    a.click();
    window.URL.revokeObjectURL(url);
    a.remove();
}

// A history card's entry: by the card's id (fallback ids included), else by task id or filename.
function _historyTaskById(id) {
    const card = globalThis.historyCardTasks?.get(id);
    return card || fullTaskHistory.find(t => (t.task_id || t.filename) === id);
}

function downloadSrtById(id) {
    const task = _historyTaskById(id);
    if (task?.result?.text) {
        downloadSrt(task.filename, task.result.text);
    } else {
        alert("Transcription content not found in history.");
    }
}

function formatDur(sec) {
    if (!_isValidDuration(sec)) return "00:00:00";
    const h = Math.floor(sec / 3600);
    const m = Math.floor((sec % 3600) / 60);
    const s = Math.floor(sec % 60);
    return `${_pad2(h)}:${_pad2(m)}:${_pad2(s)}`;
}

function _isValidDuration(sec) {
    return sec !== undefined && sec !== null && sec >= 0;
}

function _pad2(value) {
    return String(value).padStart(2, '0');
}

function formatDDHHMMSS(sec) {
    if (sec === undefined || sec === null || sec < 0) return "0d 0h 0m";
    const d = Math.floor(sec / 86400);
    const h = Math.floor((sec % 86400) / 3600);
    const m = Math.floor((sec % 3600) / 60);
    return `${d}d ${h}h ${m}m`;
}

function getTimerText(t, now) {
    const startTime = t.start_time ?? now;
    const startActive = t.start_active ?? startTime;
    if (t.status === 'queued') {
        return 'Queued for: ' + formatDur(now - startTime);
    }
    const activeDur = formatDur(now - startActive);
    const queueDur = formatDur(startActive - startTime);
    return 'Running: ' + activeDur + ' (Queue: ' + queueDur + ')';
}

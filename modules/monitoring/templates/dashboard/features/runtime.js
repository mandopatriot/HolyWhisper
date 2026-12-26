let latestStatusRequestSeq = 0;

function _renderStatusData(data) {
    const now = Date.now() / 1000;
    const tasks = data.tasks || [];
    _renderTopStats(data);
    _renderQueueCounters(data);
    _updateTelemetryState(data, now);
    const historicalSpeeds = _refreshHistoryAndTabs(data);
    _autoScrollTaskBuffers();
    _renderAnalyticsGrid(data);
    _renderHardwarePool(data);
    _renderActiveTaskList(data, now, historicalSpeeds);
    bindToggleHandlers();
    _cleanupTimelineForTasks(tasks);
    _renderLastUpdate();
}

// options.force: one refresh even while Refresh is paused (opening a task's live section).
function _refreshAllowed(options) {
    return refreshEnabled || Boolean(options?.force);
}

// The timer waits for a refresh under way: on a slow line the next one overtook it each time, and nothing was ever drawn.
// Ten megabytes can take minutes. One that takes longer than this has probably lost its line.
const STALLED_REFRESH_MS = 300000;
let refreshStartedAt = 0;

function refreshOnTimer() {
    if (Date.now() - refreshStartedAt > STALLED_REFRESH_MS) {
        void updateStats();
    }
}

// What a refresh under way brings is older than what the page shows now.
function dropRunningRefresh() {
    latestStatusRequestSeq += 1;
    refreshStartedAt = 0;
}

async function updateStats(options) {
    if (!_refreshAllowed(options)) return;
    const requestSeq = ++latestStatusRequestSeq;
    refreshStartedAt = Date.now();
    try {
        const data = await _loadStatusWithDetails(requestSeq);
        if (data) {
            _renderStatusData(data);
        }
    } catch (e) { console.error(e); }
    if (requestSeq === latestStatusRequestSeq) {
        refreshStartedAt = 0;
    }
}

// /status carries no history or task details: those come from /history and /system/tasks/{id},
// which need the admin key when ADMIN_API_KEY is set. Null when the status is unusable, or when a
// newer refresh started meanwhile (checked again after the details, so it never renders over one).
async function _loadStatusWithDetails(requestSeq) {
    const [data, history] = await Promise.all([_fetchStatusData(), _fetchHistoryData()]);
    if (requestSeq !== latestStatusRequestSeq || !_hasValidStatusData(data)) {
        return null;
    }
    data.history = history;
    await _attachOpenTaskDetails(data);
    return requestSeq === latestStatusRequestSeq ? data : null;
}

// The admin-only requests are bounded, so a stalled one can't hold up the /status render.
const ADMIN_FETCH_TIMEOUT_MS = 5000;

async function _fetchAdmin(url) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), ADMIN_FETCH_TIMEOUT_MS);
    try {
        return await fetch(url, { headers: getAuthHeaders(null, true), signal: controller.signal });
    } finally {
        clearTimeout(timer);
    }
}

// An older refresh that answers late says nothing about the key typed since.
function _noteKeyAnswerOf(refresh, key, response) {
    if (refresh === latestStatusRequestSeq) {
        noteKeyAnswer(key, response);
    }
}

// Never throws: a failed /history must not keep a good /status from rendering.
async function _fetchHistoryData() {
    const refresh = latestStatusRequestSeq;
    try {
        const response = await _fetchAdmin('/history');
        _noteKeyAnswerOf(refresh, 'Admin API Key', response);
        if (refresh === latestStatusRequestSeq) {
            await noteRefusal(response);
        }
        if (!response.ok) {
            console.warn('History fetch failed:', response.status, response.statusText);
            return null;
        }
        return await response.json();
    } catch (e) {
        console.warn('History fetch failed:', e);
        return null;
    }
}

// The live text of each active task whose live section is open, in the
// same order the list renders them in (the sections are keyed by position).
async function _attachOpenTaskDetails(data) {
    const ordered = _filteredActiveTasks(data.tasks || []).slice().sort(_compareTaskOrder);
    const open = ordered.filter((task, index) => _isTaskSectionOpen(_makeOpaqueDomKey(index)));
    await Promise.all(open.map(_attachTaskDetail));
}

function _isTaskSectionOpen(domKey) {
    return expandedElements.has(`${domKey}_live`);
}

// The last detail seen per task: a failed fetch reuses it, so an open panel isn't blanked.
const lastTaskDetails = new Map();
const LAST_TASK_DETAILS_LIMIT = 20;

// Never throws: one task's failed detail must not keep the rest of the refresh from rendering.
async function _attachTaskDetail(task) {
    if (!task.task_id) {
        return;
    }
    try {
        const response = await _fetchAdmin(`/system/tasks/${encodeURIComponent(task.task_id)}`);
        if (response.ok) {
            _rememberTaskDetail(task.task_id, await response.json());
        }
    } catch (e) {
        console.warn('Task detail fetch failed:', e);
    }
    Object.assign(task, lastTaskDetails.get(task.task_id) || {});
}

function _rememberTaskDetail(taskId, detail) {
    lastTaskDetails.delete(taskId);
    lastTaskDetails.set(taskId, { live_text: detail.live_text });
    if (lastTaskDetails.size > LAST_TASK_DETAILS_LIMIT) {
        lastTaskDetails.delete(lastTaskDetails.keys().next().value);
    }
}

// /status is small. When its answer got lost, the next refresh asks again after this and not after STALLED_REFRESH_MS.
const STATUS_FETCH_TIMEOUT_MS = 30000;

async function _fetchStatusData() {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), STATUS_FETCH_TIMEOUT_MS);
    try {
        return await _readStatusData(controller.signal);
    } finally {
        clearTimeout(timer);
    }
}

async function _readStatusData(signal) {
    const refresh = latestStatusRequestSeq;
    const response = await fetch('/status', { headers: getAuthHeaders(), signal });
    _noteKeyAnswerOf(refresh, 'API Key', response);
    if (!response.ok) {
        console.warn('Status fetch failed:', response.status, response.statusText);
        return null;
    }
    return await response.json();
}

function _hasValidStatusData(data) {
    if (data?.system) {
        return true;
    }
    console.warn('Incomplete status data received');
    return false;
}

function _renderTopStats(data) {
    // version_display carries the image edition (e.g. "1.4.0 intel"); fall back to the
    // bare version for older payloads that predate it.
    document.getElementById('app-version').innerText = `Version ${data.version_display || data.version}`;
    document.getElementById('app-cpu-val').innerText = `${data.system.app_cpu_percent}%`;
    document.getElementById('app-cpu-bar').style.width = `${Math.min(100, data.system.app_cpu_percent)}%`;
    document.getElementById('sys-cpu-val').innerText = `${Math.round(data.system.cpu_percent)}%`;
    document.getElementById('sys-cpu-bar').style.width = `${data.system.cpu_percent}%`;
    document.getElementById('app-mem-val').innerText = `${data.system.app_memory_gb.toFixed(2)} GB`;
    document.getElementById('app-mem-bar').style.width = `${(data.system.app_memory_gb / data.system.memory_total_gb) * 100}%`;
    document.getElementById('sys-mem-val').innerText = `${data.system.memory_used_gb.toFixed(2)} / ${data.system.memory_total_gb.toFixed(2)} GB`;
    document.getElementById('sys-mem-bar').style.width = `${data.system.memory_percent}%`;
}

function _renderQueueCounters(data) {
    document.getElementById('active-val').innerText = String(data.active_sessions || 0);
    document.getElementById('queued-val').innerText = String(data.queued_sessions || 0);
}

function _updateTelemetryState(data, nowSec) {
    globalThis.lastStatusData = data;
    globalThis.currentTelemetry = data.telemetry_history || [];
    rollingTelemetryBuffer.push({
        timestamp: nowSec,
        system: data.system,
        telemetry: data.telemetry
    });
    globalThis.rollingTelemetryBuffer = rollingTelemetryBuffer.filter((h) => h.timestamp >= nowSec - 600);
    _prepopulateTelemetryHistory(data, nowSec);
}

function _prepopulateTelemetryHistory(data, nowSec) {
    if (rollingTelemetryBuffer.length !== 1) {
        return;
    }
    if (!data.telemetry_history || data.telemetry_history.length === 0) {
        return;
    }
    const serverHist = data.telemetry_history.filter((h) => h.timestamp >= nowSec - 600 && h.timestamp < nowSec);
    globalThis.rollingTelemetryBuffer = [...serverHist, ...rollingTelemetryBuffer];
}

function _refreshHistoryAndTabs(data) {
    // A failed /history fetch (no admin key) keeps the last list rather than emptying it.
    if (Array.isArray(data.history)) {
        globalThis.fullTaskHistory = data.history;
    }
    const historicalSpeeds = calculateHistoricalSpeeds(fullTaskHistory);
    if (currentTab === 'charts') {
        renderCharts();
    }
    if (currentTab === 'history') {
        renderHistory();
    }
    return historicalSpeeds;
}

function _autoScrollTaskBuffers() {
    setTimeout(() => {
        document.querySelectorAll('#task-list .live-text-box').forEach((box) => {
            box.scrollTop = box.scrollHeight;
        });
    }, 100);
}

function _renderAnalyticsGrid(data) {
    if (!data.history_stats) {
        return;
    }
    document.getElementById('analytics-grid').innerHTML = `
                <div class="stat-box"><div class="stat-label">Today</div><div class="stat-value">${formatDDHHMMSS(data.history_stats.today)}</div></div>
                <div class="stat-box"><div class="stat-label">Tasks Today</div><div class="stat-value">${data.history_stats.count_today}</div></div>
                <div class="stat-box"><div class="stat-label">This Month</div><div class="stat-value">${formatDDHHMMSS(data.history_stats.this_month)}</div></div>
                <div class="stat-box"><div class="stat-label">All Time</div><div class="stat-value">${formatDDHHMMSS(data.history_stats.all_time)}</div></div>
                <div class="stat-box"><div class="stat-label">Total Tasks</div><div class="stat-value">${data.history_stats.count_all_time}</div></div>
                <div class="stat-box"><div class="stat-label">Service Uptime</div><div class="stat-value">${formatDDHHMMSS(data.uptime_sec)}</div></div>
            `;
}

function _renderHardwarePool(data) {
    const units = data.hardware_units || [];
    document.getElementById('hw-pool').innerHTML = units.map((unit) => _renderHardwareCard(unit, data)).join('');
}

function _hardwareUsageBadge(isUsed) {
    return {
        statusText: isUsed ? 'Used' : 'Not used',
        statusClass: isUsed ? 'status-used' : 'status-idle'
    };
}

function _hardwareEngineStatusBadge(rawValue) {
    const candidate = String(rawValue ?? '').trim();
    const placeholders = ['', 'unknown', 'none', 'null', 'undefined', 'resuming', 'n/a', 'na', 'not available'];
    const raw = placeholders.includes(candidate.toLowerCase()) ? 'ready' : candidate;
    const cssClass = raw.replace(/[^a-zA-Z0-9_-]/g, '').toLowerCase() || 'ready';
    return { raw, cssClass, safe: escapeHtml(raw) };
}

// "Inference" and "Vocal Isolation", not "Whisper" and "UVR". The old pair named two
// third-party MODELS at different granularities -- and both are configurable (ASR_MODEL,
// VOCAL_SEPARATION_MODEL), so a deployment running a non-Whisper model had a badge that was
// simply wrong. The stage each one performs does not change when the model does.
const HW_STAGE_LABELS = { asr: 'Inference', uvr: 'Vocal Isolation' };

function _executionChip(execution) {
    // Absent on an older payload; render nothing rather than an empty chip.
    if (!execution?.device) {
        return '';
    }
    const fallback = execution.fallback === true;
    // "CPU fallback" is the whole point of this chip: the card already names an
    // accelerator, so the fact worth surfacing is when the work did NOT land there.
    const text = fallback ? 'CPU fallback' : execution.device;
    const cssClass = fallback ? 'hw-exec hw-exec-fallback' : 'hw-exec';
    return `<span class="${cssClass}" title="${escapeHtml(_executionTitle(execution))}">${escapeHtml(text)}</span>`;
}

function _executionTitle(execution) {
    // "measured" separates a fact from a prediction: one was read off a loaded engine or
    // separator, the other is where the work will go once something loads.
    return execution.measured
        ? `Reported by the loaded engine: running on ${execution.device}`
        : `Resolved from configuration; nothing is loaded yet, so this is where it will run: ${execution.device}`;
}

function _engineRow(labelKey, status, execution) {
    const badge = _hardwareEngineStatusBadge(status);
    return `
                        <div class="hw-engine-row">
                            <span class="badge badge-${badge.cssClass} hw-engine-badge">${HW_STAGE_LABELS[labelKey]}: ${badge.safe}</span>
                            ${_executionChip(execution)}
                        </div>`;
}

function _renderHardwareCard(unit, data) {
    const usage = _resolveHardwareUsage(unit, data);
    const { statusText, statusClass } = _hardwareUsageBadge(usage.isUsed);
    const safeType = escapeHtml(unit.type ?? 'Unknown');
    const safeName = escapeHtml(unit.name ?? 'Unnamed Unit');
    return `
                <div class="hw-card">
                    <div class="hw-card-title"><span class="material-icons-sharp" style="font-size:12px">${usage.icon}</span> ${safeType}</div>
                    <div style="font-size: 11px; font-weight: 500; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; margin-bottom: 2px;">${safeName}</div>
                    <div class="hw-card-status ${statusClass}" style="margin-bottom: 6px;">${statusText}</div>
                    <div style="display: flex; flex-direction: column; gap: 4px; align-items: flex-start;">
${_engineRow('asr', unit.whisper_status, unit.asr_execution)}
${_engineRow('uvr', unit.uvr_status, unit.uvr_execution)}
                    </div>
                </div>
            `;
}

function _resolveHardwareUsage(unit, data) {
    const telemetry = data.telemetry || {};
    const tasks = data.tasks || [];
    const usedFromTask = _isUnitUsedByActiveTask(unit.id, tasks);
    const usedWithUtil = _applyHardwareUtil(usedFromTask, unit.id, telemetry);
    const kind = _hardwareKind(unit);
    return _hardwareKindVisual(kind, unit, usedWithUtil, telemetry, tasks);
}

function _isUnitUsedByActiveTask(unitId, tasks) {
    return tasks.some((task) => String(task.unit_id) === String(unitId) && task.status === 'active');
}

function _applyHardwareUtil(isUsed, unitId, telemetry) {
    if (telemetry.hardware_util?.[unitId] !== undefined && !isUsed) {
        return telemetry.hardware_util[unitId] > 0;
    }
    return isUsed;
}

function _hardwareKind(unit) {
    const fixedKinds = {
        NPU: 'npu',
        CPU: 'cpu',
        CUDA: 'cuda'
    };
    if (fixedKinds[unit.type]) {
        return fixedKinds[unit.type];
    }
    return _gpuOrOtherHardwareKind(unit);
}

function _gpuOrOtherHardwareKind(unit) {
    if (unit.type !== 'GPU') {
        return 'other';
    }
    return _isNvidiaGpu(unit) ? 'cuda' : 'intel-gpu';
}

function _isNvidiaGpu(unit) {
    return String(unit.name || '').includes('NVIDIA');
}

const _HARDWARE_KIND_VISUAL_BUILDERS = {
    'intel-gpu': (unit, isUsed, telemetry) => _intelGpuVisual(isUsed, telemetry),
    npu: (unit, isUsed, telemetry) => _npuVisual(isUsed, telemetry),
    cuda: (unit, isUsed, telemetry) => _cudaVisual(unit, isUsed, telemetry),
    cpu: (unit, isUsed, telemetry, tasks) => _cpuVisual(isUsed, tasks)
};

function _hardwareKindVisual(kind, unit, isUsed, telemetry, tasks) {
    const builder = _HARDWARE_KIND_VISUAL_BUILDERS[kind];
    return builder ? builder(unit, isUsed, telemetry, tasks) : { icon: 'memory', isUsed };
}

function _intelGpuVisual(isUsed, telemetry) {
    const inferredUsed = !isUsed && telemetry.hardware_util === undefined ? (telemetry.intel_gpu_load || 0) > 0 : isUsed;
    return { icon: 'developer_board', isUsed: inferredUsed };
}

function _npuVisual(isUsed, telemetry) {
    const inferredUsed = !isUsed && telemetry.hardware_util === undefined ? (telemetry.npu_load || 0) > 0 : isUsed;
    return { icon: 'psychology_alt', isUsed: inferredUsed };
}

function _cudaVisual(unit, isUsed, telemetry) {
    const idx = Number.parseInt(String(unit.id || '').split(':')[1] || 0, 10);
    const inferredUsed = !isUsed && telemetry.hardware_util === undefined ? _isCudaUtilUsed(telemetry, idx) : isUsed;
    return { icon: 'rocket_launch', isUsed: inferredUsed };
}

function _isCudaUtilUsed(telemetry, idx) {
    if (!telemetry.nvidia?.[idx]) {
        return false;
    }
    return telemetry.nvidia[idx].util > 0;
}

function _cpuVisual(isUsed, tasks) {
    const inferredUsed = isUsed ? true : tasks.some((task) => task.unit_id === 'CPU' && task.status === 'active');
    return { icon: 'settings_input_component', isUsed: inferredUsed };
}

function _renderLastUpdate() {
    document.getElementById('last-update').innerText = `Updated: ${new Date().toLocaleTimeString()}`;
}

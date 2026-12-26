const path = require("path");
const { JSDOM } = require("jsdom");
const { loadScriptInContext, evalInContext } = require("./helpers");

function buildStatusData(overrides = {}) {
  return {
    version: "1.3.0",
    system: {
      app_cpu_percent: 5,
      cpu_percent: 20,
      app_memory_gb: 1.2,
      memory_total_gb: 16,
      memory_used_gb: 6,
      memory_percent: 37.5,
    },
    active_sessions: 1,
    queued_sessions: 0,
    telemetry_history: [],
    telemetry: {},
    history: [],
    history_stats: {
      today: 120,
      count_today: 2,
      this_month: 3600,
      all_time: 7200,
      count_all_time: 5,
    },
    uptime_sec: 500,
    hardware_units: [],
    tasks: [],
    ...overrides,
  };
}

describe("runtime.js", () => {
  let dom;
  let context;
  let fetchMock;

  beforeEach(() => {
    dom = new JSDOM(`<!doctype html><html><body>
      <div id="app-version"></div>
      <div id="app-cpu-val"></div>
      <div id="app-cpu-bar" style="width:0%"></div>
      <div id="sys-cpu-val"></div>
      <div id="sys-cpu-bar" style="width:0%"></div>
      <div id="app-mem-val"></div>
      <div id="app-mem-bar" style="width:0%"></div>
      <div id="sys-mem-val"></div>
      <div id="sys-mem-bar" style="width:0%"></div>
      <div id="active-val"></div>
      <div id="queued-val"></div>
      <div id="analytics-grid"></div>
      <div id="hw-pool"></div>
      <div id="last-update"></div>
      <div id="task-list"></div>
      <div id="key-notice" style="display:none"><strong id="key-notice-name"></strong></div>
      <div id="refusal-notice" style="display:none"></div>
    </body></html>`);

    // Answers by URL: /status carries no history or task details, which come from /history and
    // /system/tasks/{id}. A test's one-off response still goes to the first fetch of a refresh,
    // which is /status.
    fetchMock = vi.fn(async (url) => {
      if (url === "/history") {
        return { ok: true, json: async () => [] };
      }
      if (String(url).startsWith("/system/tasks/")) {
        return { ok: true, json: async () => ({ live_text: "live words", logs: ["log line"] }) };
      }
      return { ok: true, json: async () => buildStatusData() };
    });

    context = loadScriptInContext(path.join(__dirname, "../../modules/monitoring/templates/dashboard/core/utils.js"), {
      document: dom.window.document,
      Date,
      Math,
      setTimeout,
      clearTimeout,
      AbortController,
      fetch: fetchMock,
      refreshEnabled: true,
      currentTab: "active",
      currentTelemetry: [],
      rollingTelemetryBuffer: [],
      lastStatusData: null,
      fullTaskHistory: [],
      renderCharts: vi.fn(),
      renderHistory: vi.fn(),
      calculateHistoricalSpeeds: vi.fn(() => ({})),
      _renderActiveTaskList: vi.fn(),
      _filteredActiveTasks: (tasks) => tasks,
      _compareTaskOrder: () => 0,
      _makeOpaqueDomKey: (index) => `task-${index}`,
      expandedElements: new Set(),
      bindToggleHandlers: vi.fn(),
      _cleanupTimelineForTasks: vi.fn(),
    });
    context = loadScriptInContext(path.join(__dirname, "../../modules/monitoring/templates/dashboard/features/runtime.js"), context);
  });

  describe("_hasValidStatusData", () => {
    it("is true only when data.system is present", () => {
      expect(context._hasValidStatusData({ system: {} })).toBe(true);
      expect(context._hasValidStatusData({})).toBe(false);
      expect(context._hasValidStatusData(null)).toBe(false);
    });
  });

  describe("_renderTopStats / _renderQueueCounters / _renderAnalyticsGrid", () => {
    it("renders top stats from status data", () => {
      context._renderTopStats(buildStatusData());
      expect(dom.window.document.getElementById("app-version").innerText).toBe("Version 1.3.0");
      expect(dom.window.document.getElementById("app-cpu-val").innerText).toBe("5%");
      expect(dom.window.document.getElementById("sys-cpu-val").innerText).toBe("20%");
      expect(dom.window.document.getElementById("app-mem-val").innerText).toBe("1.20 GB");
      expect(dom.window.document.getElementById("sys-mem-val").innerText).toBe("6.00 / 16.00 GB");
    });

    it("prefers version_display, which carries the image edition", () => {
      // Two containers can run the same VERSION with completely different accelerator
      // support, so the dashboard shows the edition alongside it. Only the fallback was
      // covered, which passes identically whether version_display is read or ignored.
      context._renderTopStats(buildStatusData({ version_display: "1.3.0 intel" }));
      expect(dom.window.document.getElementById("app-version").innerText).toBe("Version 1.3.0 intel");
    });

    it("falls back to the bare version for payloads that predate version_display", () => {
      context._renderTopStats(buildStatusData({ version_display: undefined }));
      expect(dom.window.document.getElementById("app-version").innerText).toBe("Version 1.3.0");
    });

    it("renders queue counters, defaulting to 0", () => {
      context._renderQueueCounters({ active_sessions: 3, queued_sessions: 2 });
      expect(dom.window.document.getElementById("active-val").innerText).toBe("3");
      expect(dom.window.document.getElementById("queued-val").innerText).toBe("2");

      context._renderQueueCounters({});
      expect(dom.window.document.getElementById("active-val").innerText).toBe("0");
      expect(dom.window.document.getElementById("queued-val").innerText).toBe("0");
    });

    it("renders the analytics grid from history_stats", () => {
      context._renderAnalyticsGrid(buildStatusData());
      const html = dom.window.document.getElementById("analytics-grid").innerHTML;
      expect(html).toContain("Tasks Today");
      expect(html).toContain("Total Tasks");
    });

    it("leaves analytics grid untouched when history_stats missing", () => {
      const grid = dom.window.document.getElementById("analytics-grid");
      grid.innerHTML = "sentinel";
      context._renderAnalyticsGrid({});
      expect(grid.innerHTML).toBe("sentinel");
    });
  });

  describe("_updateTelemetryState / _prepopulateTelemetryHistory", () => {
    it("filters the rolling buffer to the last 600 seconds", () => {
      const now = 10_000;
      evalInContext(context, `rollingTelemetryBuffer = [{ timestamp: ${now - 1000} }]`);
      context._updateTelemetryState(buildStatusData({ telemetry_history: [] }), now);
      const buffer = evalInContext(context, "rollingTelemetryBuffer");
      expect(buffer.every((entry) => entry.timestamp >= now - 600)).toBe(true);
      expect(buffer[buffer.length - 1].system).toBeTruthy();
    });

    it("backfills server telemetry history only on the first buffer entry", () => {
      const now = 10_000;
      evalInContext(context, "rollingTelemetryBuffer = []");
      const serverHistory = [{ timestamp: now - 100 }, { timestamp: now - 50 }];
      context._updateTelemetryState(buildStatusData({ telemetry_history: serverHistory }), now);
      const buffer = evalInContext(context, "rollingTelemetryBuffer");
      expect(buffer.length).toBe(3);
    });

    it("does not backfill when the buffer already has more than one entry", () => {
      const now = 10_000;
      evalInContext(context, `rollingTelemetryBuffer = [{ timestamp: ${now - 10} }, { timestamp: ${now - 5} }]`);
      context._updateTelemetryState(buildStatusData({ telemetry_history: [{ timestamp: now - 100 }] }), now);
      const buffer = evalInContext(context, "rollingTelemetryBuffer");
      expect(buffer.length).toBe(3);
    });

    it("skips backfill when server telemetry_history is empty", () => {
      const now = 10_000;
      evalInContext(context, "rollingTelemetryBuffer = []");
      context._updateTelemetryState(buildStatusData({ telemetry_history: [] }), now);
      const buffer = evalInContext(context, "rollingTelemetryBuffer");
      expect(buffer.length).toBe(1);
    });
  });

  describe("hardware-kind inference", () => {
    it("maps fixed unit types directly", () => {
      expect(context._hardwareKind({ type: "NPU" })).toBe("npu");
      expect(context._hardwareKind({ type: "CPU" })).toBe("cpu");
      expect(context._hardwareKind({ type: "CUDA" })).toBe("cuda");
    });

    it("classifies GPU units as cuda or intel-gpu based on name", () => {
      expect(context._hardwareKind({ type: "GPU", name: "NVIDIA RTX 4090" })).toBe("cuda");
      expect(context._hardwareKind({ type: "GPU", name: "Intel Arc" })).toBe("intel-gpu");
    });

    it("falls back to other for unknown types", () => {
      expect(context._hardwareKind({ type: "TPU" })).toBe("other");
    });

    it("_isUnitUsedByActiveTask matches active tasks by unit id", () => {
      const tasks = [{ unit_id: "GPU.0", status: "active" }, { unit_id: "GPU.1", status: "queued" }];
      expect(context._isUnitUsedByActiveTask("GPU.0", tasks)).toBe(true);
      expect(context._isUnitUsedByActiveTask("GPU.1", tasks)).toBe(false);
      expect(context._isUnitUsedByActiveTask("GPU.2", tasks)).toBe(false);
    });

    it("_applyHardwareUtil overrides false usage using telemetry util", () => {
      const telemetry = { hardware_util: { "GPU.0": 42 } };
      expect(context._applyHardwareUtil(false, "GPU.0", telemetry)).toBe(true);
      expect(context._applyHardwareUtil(true, "GPU.0", telemetry)).toBe(true);
      expect(context._applyHardwareUtil(false, "GPU.1", telemetry)).toBe(false);
      expect(context._applyHardwareUtil(false, "GPU.0", { hardware_util: { "GPU.0": 0 } })).toBe(false);
    });

    it("_isCudaUtilUsed reads nvidia telemetry by index", () => {
      expect(context._isCudaUtilUsed({ nvidia: [{ util: 5 }] }, 0)).toBe(true);
      expect(context._isCudaUtilUsed({ nvidia: [{ util: 0 }] }, 0)).toBe(false);
      expect(context._isCudaUtilUsed({}, 0)).toBe(false);
      expect(context._isCudaUtilUsed({ nvidia: [] }, 0)).toBe(false);
    });

    it("_cpuVisual infers usage from active CPU tasks when not already used", () => {
      expect(context._cpuVisual(true, []).isUsed).toBe(true);
      expect(context._cpuVisual(false, [{ unit_id: "CPU", status: "active" }]).isUsed).toBe(true);
      expect(context._cpuVisual(false, [{ unit_id: "CPU", status: "queued" }]).isUsed).toBe(false);
    });

    it("dispatches visuals per kind via _hardwareKindVisual", () => {
      expect(context._hardwareKindVisual("npu", {}, true, {}, []).icon).toBe("psychology_alt");
      expect(context._hardwareKindVisual("cpu", {}, false, {}, []).icon).toBe("settings_input_component");
      expect(context._hardwareKindVisual("intel-gpu", {}, true, {}, []).icon).toBe("developer_board");
      expect(context._hardwareKindVisual("cuda", { id: "CUDA:0" }, true, {}, []).icon).toBe("rocket_launch");
      expect(context._hardwareKindVisual("other", {}, false, {}, []).icon).toBe("memory");
    });

    it("infers intel-gpu/npu usage from legacy telemetry load when hardware_util absent", () => {
      expect(context._intelGpuVisual(false, { intel_gpu_load: 10 }).isUsed).toBe(true);
      expect(context._intelGpuVisual(false, { hardware_util: {}, intel_gpu_load: 10 }).isUsed).toBe(false);
      expect(context._npuVisual(false, { npu_load: 5 }).isUsed).toBe(true);
    });
  });

  describe("_renderHardwareCard / _resolveHardwareUsage", () => {
    it("renders a used-vs-idle badge and status text", () => {
      const data = { telemetry: {}, tasks: [{ unit_id: "CPU", status: "active" }] };
      const html = context._renderHardwareCard({ id: "CPU", type: "CPU", name: "Host CPU" }, data);
      expect(html).toContain("Used");
      expect(html).toContain("status-used");

      const idleHtml = context._renderHardwareCard({ id: "CPU", type: "CPU", name: "Host CPU" }, { telemetry: {}, tasks: [] });
      expect(idleHtml).toContain("Not used");
      expect(idleHtml).toContain("status-idle");
    });

    it("escapes an XSS-bearing unit name/type", () => {
      const html = context._renderHardwareCard(
        { id: "X", type: "<script>alert(1)</script>", name: "<img src=x onerror=alert(1)>" },
        { telemetry: {}, tasks: [] }
      );
      expect(html).not.toContain("<script>");
      expect(html).not.toContain("<img src=x");
    });

    it("defaults missing name/type to placeholder text", () => {
      const html = context._renderHardwareCard({ id: "X" }, { telemetry: {}, tasks: [] });
      expect(html).toContain("Unknown");
      expect(html).toContain("Unnamed Unit");
    });

    it("_renderHardwarePool renders one card per hardware unit", () => {
      context._renderHardwarePool({
        hardware_units: [
          { id: "CPU", type: "CPU", name: "Host CPU" },
          { id: "GPU.0", type: "GPU", name: "Intel GPU" },
        ],
        telemetry: {},
        tasks: [],
      });
      const html = dom.window.document.getElementById("hw-pool").innerHTML;
      expect(html).toContain("Host CPU");
      expect(html).toContain("Intel GPU");
    });

    it("labels the two stages by what they do, not by the model that happens to do it", () => {
      // "Whisper" and "UVR" were both third-party MODEL names, and both are configurable
      // (ASR_MODEL / VOCAL_SEPARATION_MODEL) -- so the badges could be flatly wrong.
      const html = context._renderHardwareCard(
        { id: "CPU", type: "CPU", name: "Host CPU", uvr_status: "ready", whisper_status: "ready" },
        { telemetry: {}, tasks: [] }
      );
      expect(html).toContain("Inference: ready");
      expect(html).toContain("Vocal Isolation: ready");
      expect(html).not.toContain("Whisper:");
      expect(html).not.toContain("UVR:");
    });

    it("shows where the work actually landed next to each stage", () => {
      const html = context._renderHardwareCard(
        {
          id: "CUDA.0",
          type: "CUDA",
          name: "NVIDIA GPU",
          whisper_status: "busy",
          uvr_status: "loaded",
          asr_execution: { device: "CUDA", accelerated: true, fallback: false, measured: true },
          uvr_execution: { device: "CUDA", accelerated: true, fallback: false, measured: true },
        },
        { telemetry: {}, tasks: [] }
      );
      expect(html).toContain("Inference: busy");
      expect(html).toContain(">CUDA<");
      expect(html).not.toContain("hw-exec-fallback");
    });

    it("calls out a CPU fallback on an accelerator unit", () => {
      // The Intel NPU builds a Whisper pipeline it cannot execute, so the engine moves
      // itself to the CPU. The card still says "NPU", which is exactly why this chip has
      // to say otherwise.
      const html = context._renderHardwareCard(
        {
          id: "NPU.0",
          type: "NPU",
          name: "Intel(R) AI Boost",
          whisper_status: "ready",
          uvr_status: "loaded",
          asr_execution: { device: "CPU", accelerated: false, fallback: true, measured: true },
          uvr_execution: { device: "Intel NPU", accelerated: true, fallback: false, measured: true },
        },
        { telemetry: {}, tasks: [] }
      );
      expect(html).toContain("hw-exec-fallback");
      expect(html).toContain("CPU fallback");
      // Only transcription fell back; vocal isolation genuinely runs on the NPU.
      expect(html).toContain("Intel NPU");
      expect(html.match(/hw-exec-fallback/g)).toHaveLength(1);
    });

    it("distinguishes a measured device from a predicted one in the tooltip", () => {
      const measured = context._executionChip({ device: "CUDA", fallback: false, measured: true });
      const predicted = context._executionChip({ device: "CUDA", fallback: false, measured: false });
      expect(measured).toContain("Reported by the loaded engine");
      expect(predicted).toContain("Resolved from configuration");
    });

    it("renders no chip at all when the payload carries no execution data", () => {
      // An older service answering a newer dashboard: degrade to the previous display
      // rather than showing an empty or "undefined" chip.
      expect(context._executionChip(undefined)).toBe("");
      expect(context._executionChip({})).toBe("");
    });
  });

  describe("_renderLastUpdate", () => {
    it("writes an 'Updated:' timestamp", () => {
      context._renderLastUpdate();
      expect(dom.window.document.getElementById("last-update").innerText).toContain("Updated:");
    });
  });

  describe("updateStats", () => {
    it("does nothing when refreshEnabled is false", async () => {
      evalInContext(context, "refreshEnabled = false");
      await context.updateStats();
      expect(fetchMock).not.toHaveBeenCalled();
    });

    it("fetches status and renders top stats/queue/hardware on success", async () => {
      await context.updateStats();
      expect(fetchMock).toHaveBeenCalledWith("/status", { headers: expect.any(Object), signal: expect.anything() });
      expect(dom.window.document.getElementById("app-version").innerText).toBe("Version 1.3.0");
      expect(evalInContext(context, "lastStatusData")).toBeTruthy();
    });

    it("does not render when the fetch response is not ok", async () => {
      fetchMock.mockResolvedValueOnce({ ok: false, status: 500, statusText: "Server Error" });
      await context.updateStats();
      expect(evalInContext(context, "lastStatusData")).toBeNull();
    });

    it("does not render when the response is missing data.system", async () => {
      fetchMock.mockResolvedValueOnce({ ok: true, json: async () => ({}) });
      await context.updateStats();
      expect(evalInContext(context, "lastStatusData")).toBeNull();
    });

    it("ignores a stale response that resolves after a newer request started", async () => {
      let resolveFirst;
      const firstPromise = new Promise((resolve) => {
        resolveFirst = () => resolve({ ok: true, json: async () => buildStatusData({ version: "stale" }) });
      });
      // Each refresh also asks /history, so the responses go by URL: the first /status call
      // waits on firstPromise, the second answers at once.
      let statusCalls = 0;
      fetchMock.mockImplementation(async (url) => {
        if (url !== "/status") {
          return { ok: true, json: async () => [] };
        }
        statusCalls += 1;
        return statusCalls === 1 ? firstPromise : { ok: true, json: async () => buildStatusData({ version: "fresh" }) };
      });

      const firstCall = context.updateStats();
      const secondCall = context.updateStats();
      await secondCall;
      resolveFirst();
      await firstCall;

      expect(dom.window.document.getElementById("app-version").innerText).toBe("Version fresh");
    });

    it("takes the history from /history with the admin key, not from /status", async () => {
      const history = [{ task_id: "h1", status: "completed" }];
      fetchMock.mockImplementation(async (url) =>
        url === "/history" ? { ok: true, json: async () => history } : { ok: true, json: async () => buildStatusData() }
      );
      await context.updateStats();
      expect(fetchMock).toHaveBeenCalledWith("/history", expect.objectContaining({ headers: expect.any(Object) }));
      expect(evalInContext(context, "fullTaskHistory")).toEqual(history);
    });

    it("keeps the last history when /history is refused", async () => {
      evalInContext(context, `fullTaskHistory = [{ task_id: "kept" }]`);
      fetchMock.mockImplementation(async (url) =>
        url === "/history" ? { ok: false, status: 401, statusText: "Unauthorized" } : { ok: true, json: async () => buildStatusData() }
      );
      await context.updateStats();
      expect(evalInContext(context, "fullTaskHistory")).toEqual([{ task_id: "kept" }]);
    });

    it("names the refused key until it is accepted, the API key first", async () => {
      const notice = async (...refused) => {
        fetchMock.mockImplementation(async (url) => ({ ok: false, status: refused.includes(url) ? 401 : 503 }));
        await context.updateStats();
        return [dom.window.document.getElementById("key-notice").style.display, dom.window.document.getElementById("key-notice-name").textContent];
      };
      expect(await notice("/status", "/history")).toEqual(["flex", "API Key"]);
      expect(await notice("/history")).toEqual(["flex", "Admin API Key"]);
      expect(await notice()).toEqual(["none", ""]);
    });

    it("doesn't ask for a key again when an older refresh answers late", async () => {
      const late = [];
      fetchMock.mockImplementation((url) => new Promise((resolve) => late.push(() => resolve({ ok: false, status: 401, url }))));
      const older = context.updateStats();
      fetchMock.mockImplementation(async (url) => ({ ok: true, status: 200, json: async () => (url === "/history" ? [] : buildStatusData()) }));
      await context.updateStats();
      late.forEach((answer) => answer());
      await older;
      expect(late).toHaveLength(2);
      expect(dom.window.document.getElementById("key-notice").style.display).toBe("none");
    });

    it("shows nothing for a 403 that isn't the server's own, such as a proxy's page", async () => {
      const refused = { ok: false, status: 403, json: async () => JSON.parse("<html>") };
      refused.clone = () => refused;
      fetchMock.mockImplementation(async (url) => (url === "/history" ? refused : { ok: true, json: async () => buildStatusData() }));
      await context.updateStats();
      expect(dom.window.document.getElementById("refusal-notice").style.display).toBe("none");
      expect(dom.window.document.getElementById("app-version").innerText).toBe("Version 1.3.0");
    });

    it("shows what the server says to a page it refuses, until it answers again", async () => {
      const notice = async (status, error) => {
        const history = { ok: status === 200, status, json: async () => ({ error }) };
        history.clone = () => history;
        fetchMock.mockImplementation(async (url) => (url === "/history" ? history : { ok: true, json: async () => buildStatusData() }));
        await context.updateStats();
        const shown = dom.window.document.getElementById("refusal-notice");
        return [shown.style.display, shown.textContent];
      };
      expect(await notice(403, "Set TRUSTED_HOSTS=<b>name</b>.")).toEqual(["block", "Set TRUSTED_HOSTS=<b>name</b>."]);
      expect(await notice(401, "Unauthorized")).toEqual(["none", ""]);
      expect(await notice(403, "again")).toEqual(["block", "again"]);
      expect(await notice(200)).toEqual(["none", ""]);
    });

    it("still renders /status when /history fails at the network level", async () => {
      fetchMock.mockImplementation(async (url) => {
        if (url === "/history") throw new Error("network down");
        return { ok: true, json: async () => buildStatusData() };
      });
      await context.updateStats();
      expect(dom.window.document.getElementById("app-version").innerText).toBe("Version 1.3.0");
    });

    it("does not render a refresh whose task details arrive after a newer refresh", async () => {
      let releaseDetail;
      const slowDetail = new Promise((resolve) => {
        releaseDetail = () => resolve({ ok: true, json: async () => ({ live_text: "old", logs: [] }) });
      });
      let statusCalls = 0;
      fetchMock.mockImplementation(async (url) => {
        if (url === "/history") return { ok: true, json: async () => [] };
        if (String(url).startsWith("/system/tasks/")) return statusCalls === 1 ? slowDetail : { ok: true, json: async () => ({}) };
        statusCalls += 1;
        const status = buildStatusData({ version: statusCalls === 1 ? "stale" : "fresh" });
        status.tasks = [{ task_id: "open-1" }];
        return { ok: true, json: async () => status };
      });
      evalInContext(context, `expandedElements.add("task-0_live")`);
      const first = context.updateStats();
      await new Promise((resolve) => setTimeout(resolve, 0));
      await context.updateStats();
      releaseDetail();
      await first;
      expect(dom.window.document.getElementById("app-version").innerText).toBe("Version fresh");
    });

    it("still renders when an open task's detail fails at the network level", async () => {
      const status = buildStatusData();
      status.tasks = [{ task_id: "open-1" }];
      fetchMock.mockImplementation(async (url) => {
        if (url === "/history") return { ok: true, json: async () => [] };
        if (String(url).startsWith("/system/tasks/")) throw new Error("network down");
        return { ok: true, json: async () => status };
      });
      evalInContext(context, `expandedElements.add("task-0_live")`);
      await context.updateStats();
      expect(context._renderActiveTaskList).toHaveBeenCalled();
    });

    it("fetches the live text only for a task whose section is open", async () => {
      const status = buildStatusData();
      status.tasks = [{ task_id: "open-1" }, { task_id: "closed-2" }];
      fetchMock.mockImplementation(async (url) => {
        if (url === "/history") return { ok: true, json: async () => [] };
        if (String(url).startsWith("/system/tasks/")) return { ok: true, json: async () => ({ live_text: "words", logs: ["l1"] }) };
        return { ok: true, json: async () => status };
      });
      evalInContext(context, `expandedElements.add("task-0_live")`);
      await context.updateStats();
      const urls = fetchMock.mock.calls.map((call) => call[0]);
      expect(urls).toContain("/system/tasks/open-1");
      expect(urls).not.toContain("/system/tasks/closed-2");
      const rendered = context._renderActiveTaskList.mock.calls[0][0].tasks;
      expect(rendered[0]).toEqual({ task_id: "open-1", live_text: "words" });
      expect(rendered[1].live_text).toBeUndefined();
    });

    it("refreshes once while paused when forced (a task section was opened)", async () => {
      evalInContext(context, "refreshEnabled = false");
      await context.updateStats({ force: true });
      expect(fetchMock).toHaveBeenCalledWith("/status", { headers: expect.any(Object), signal: expect.anything() });
    });

    it("keeps an open task's last detail when the next detail fetch fails", async () => {
      const status = buildStatusData();
      status.tasks = [{ task_id: "open-1" }];
      let detailCalls = 0;
      fetchMock.mockImplementation(async (url) => {
        if (url === "/history") return { ok: true, json: async () => [] };
        if (String(url).startsWith("/system/tasks/")) {
          detailCalls += 1;
          if (detailCalls > 1) throw new Error("network down");
          return { ok: true, json: async () => ({ live_text: "words", logs: ["l1"] }) };
        }
        return { ok: true, json: async () => JSON.parse(JSON.stringify(status)) };
      });
      evalInContext(context, `expandedElements.add("task-0_live")`);
      await context.updateStats();
      await context.updateStats();
      const second = context._renderActiveTaskList.mock.calls[1][0].tasks[0];
      expect(second).toMatchObject({ live_text: "words" });
    });

    it("renders /status when /history stalls, once the admin fetch times out", async () => {
      context.setTimeout = (fn) => setTimeout(fn, 5);  // the 5 s bound, shortened for the test
      fetchMock.mockImplementation((url, options) => {
        if (url === "/history") {
          return new Promise((resolve, reject) => {
            options.signal.addEventListener("abort", () => reject(new Error("aborted")));
          });
        }
        return Promise.resolve({ ok: true, json: async () => buildStatusData() });
      });
      await context.updateStats();
      expect(dom.window.document.getElementById("app-version").innerText).toBe("Version 1.3.0");
    });

    it("swallows unexpected errors without throwing", async () => {
      fetchMock.mockRejectedValueOnce(new Error("network down"));
      await expect(context.updateStats()).resolves.toBeUndefined();
    });
  });

  describe("refreshOnTimer", () => {
    const drawn = () => dom.window.document.getElementById("app-version").innerText;
    const settle = () => new Promise((resolve) => { setTimeout(resolve, 0); });
    let answers;

    beforeEach(() => {
      answers = [];
      fetchMock.mockImplementation((url) => new Promise((resolve) => {
        if (url === "/history") {
          resolve({ ok: true, json: async () => [] });
        } else {
          answers.push((version) => resolve({ ok: true, json: async () => buildStatusData({ version }) }));
        }
      }));
    });

    it("waits for a refresh that takes longer than the interval, and goes on after it", async () => {
      context.refreshOnTimer();
      context.refreshOnTimer();
      context.refreshOnTimer();
      expect(answers).toHaveLength(1);
      answers[0]("1.1");
      await settle();
      expect(drawn()).toBe("Version 1.1");
      context.refreshOnTimer();
      expect(answers).toHaveLength(2);
    });

    it("goes on after a failed refresh and doesn't wait for a lost one for ever", async () => {
      fetchMock.mockRejectedValueOnce(new Error("down"));
      context.refreshOnTimer();
      await settle();
      context.refreshOnTimer();
      expect(answers).toHaveLength(1);
      context.Date = { now: () => Date.now() + 301000 };
      context.refreshOnTimer();
      expect(answers).toHaveLength(2);
    });

    it("asks again soon after a lost /status, and keeps waiting for a long /history", async () => {
      const limits = new Map();
      const answerHistory = () => Promise.resolve({ ok: true, json: () => new Promise(() => {}) });
      const lost = (url, { signal }) => new Promise((_resolve, reject) => {
        signal.addEventListener("abort", () => reject(new Error(`${url} aborted`)));
      });
      fetchMock.mockImplementation((url, options) => (url === "/history" ? answerHistory() : lost(url, options)));
      context.setTimeout = (run, wait) => { limits.set(wait, run); return wait; };
      context.refreshOnTimer();
      expect([...limits.keys()].sort((a, b) => a - b)).toEqual([5000, 30000]);
      limits.get(30000)();
      await settle();
      fetchMock.mockClear();
      context.refreshOnTimer();
      expect(fetchMock).toHaveBeenCalledWith("/status", expect.anything());
    });

    it("doesn't draw what was asked for before a purge", async () => {
      context.refreshOnTimer();
      context.dropRunningRefresh();
      answers[0]("old");
      await settle();
      expect(drawn()).not.toBe("Version old");
      context.refreshOnTimer();
      expect(answers).toHaveLength(2);
    });
  });
});

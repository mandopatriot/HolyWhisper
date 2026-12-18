// The real-backend suite runs with an admin key. E2E_ADMIN_API_KEY="" runs it without one, as a
// stock install does; only the lifecycle spec applies then (the auth and settings specs test the key).
const ADMIN_API_KEY = process.env.E2E_ADMIN_API_KEY ?? "e2e_real_admin_key";
const E2E_REAL_PORT = 9615;
const BASE_URL = `http://127.0.0.1:${E2E_REAL_PORT}`;

// What an admin request carries: the key when one is set, otherwise a same-origin Referer, which
// is what the dashboard's own requests send and what the server checks when no key is set.
function adminHeaders(extra = {}) {
  const auth = ADMIN_API_KEY ? { "X-API-Key": ADMIN_API_KEY } : { Referer: `${BASE_URL}/dashboard` };
  return { ...auth, ...extra };
}

// With a key set, the dashboard needs it for history and the live panel, as an operator types it.
async function useAdminKeyInDashboard(page) {
  if (!ADMIN_API_KEY) {
    return;
  }
  await page.click("#tab-settings");
  await page.locator("#admin-api-key-input").fill(ADMIN_API_KEY);
}

async function resetRealBackendState(request) {
  const historyResp = await request.post("/system/history/clear", { headers: adminHeaders() });
  if (!historyResp.ok()) {
    throw new Error(`resetRealBackendState: /system/history/clear failed with status ${historyResp.status()}`);
  }
  const telemetryResp = await request.post("/system/telemetry/clear", { headers: adminHeaders() });
  if (!telemetryResp.ok()) {
    throw new Error(`resetRealBackendState: /system/telemetry/clear failed with status ${telemetryResp.status()}`);
  }
}

module.exports = { ADMIN_API_KEY, E2E_REAL_PORT, adminHeaders, resetRealBackendState, useAdminKeyInDashboard };

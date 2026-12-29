const { test, expect } = require("@playwright/test");

// Every refresh draws the lists anew, and the browser reports a section that is drawn open as opened. That once started the
// next refresh, as fast as the server answered, also while Refresh was paused.
async function statusRequestsWhileOpen(page, seconds) {
  let count = 0;
  const onRequest = (request) => {
    count += new URL(request.url()).pathname === "/status" ? 1 : 0;
  };
  page.on("request", onRequest);
  await page.waitForTimeout(seconds * 1000);
  page.off("request", onRequest);
  return count;
}

async function openLiveText(page) {
  await page.locator("#task-list summary", { hasText: "LIVE SRT STREAM" }).first().click();
  await expect(page.locator("#task-list details[open] .live-text-box").first()).toBeVisible();
}

async function openHistoryLog(page) {
  await page.evaluate(() => window.showTab("history"));
  const log = page.locator("#history-list details").filter({ has: page.locator(".log-buffer") }).first();
  await log.locator("summary").first().click();
  await expect(log.locator(".log-buffer").first()).toBeVisible();
}

test.describe("Dashboard with an open section", () => {
  test.beforeEach(async ({ page, request }) => {
    await request.post("/__reset");
    await page.goto("/dashboard");
    await expect(page.locator("#task-list .task-card").first()).toBeVisible();
  });

  for (const [where, open] of [["active", openLiveText], ["history", openHistoryLog]]) {
    test(`keeps its pace in ${where}, and rests while Refresh is paused`, async ({ page }) => {
      await open(page);
      const pace = await page.evaluate(() => currentRefreshInterval);
      expect(await statusRequestsWhileOpen(page, 5)).toBeLessThanOrEqual(Math.ceil(5000 / pace) + 1);

      await page.locator("#toggle-refresh").click();
      await page.waitForTimeout(500);
      expect(await statusRequestsWhileOpen(page, 3)).toBe(0);
    });
  }
});

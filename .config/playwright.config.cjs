const path = require("path");
const { defineConfig } = require("@playwright/test");

// This file lives in .config/, and Playwright resolves relative paths (and runs the web server)
// from the config file's folder, so every path here is anchored to the repository root.
const ROOT = path.resolve(__dirname, "..");

module.exports = defineConfig({
  testDir: path.join(ROOT, "tests/e2e"),
  outputDir: path.join(ROOT, "test-results"),
  // tests/e2e/real/** is a separate project (.config/playwright.real.config.cjs) that runs
  // against the real FastAPI app instead of this suite's fixture mock server.
  testIgnore: "real/**",
  timeout: 30_000,
  expect: { timeout: 5_000 },
  fullyParallel: false,
  retries: process.env.CI ? 1 : 0,
  workers: 1,
  reporter: process.env.CI
    ? [["list", { printSteps: true }], ["html", { open: "never", outputFolder: path.join(ROOT, "playwright-report") }]]
    : [["list", { printSteps: true }]],
  use: {
    baseURL: "http://127.0.0.1:9614",
    browserName: "chromium",
    headless: true,
    trace: "retain-on-failure",
    screenshot: "only-on-failure",
    video: "retain-on-failure",
  },
  webServer: {
    command: "node tests/e2e/dashboard-fixture-server.cjs",
    cwd: ROOT,
    url: "http://127.0.0.1:9614/healthz",
    timeout: 30_000,
    reuseExistingServer: !process.env.CI,
  },
});
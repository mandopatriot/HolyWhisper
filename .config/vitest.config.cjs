const path = require("path");
const { defineConfig } = require("vitest/config");

// This file lives in .config/: the root is set explicitly, so test and coverage globs resolve
// from the repository root.
module.exports = defineConfig({
  root: path.resolve(__dirname, ".."),
  test: {
    globals: true,
    environment: "jsdom",
    include: ["tests/js/**/*.test.js"],
    coverage: {
      provider: "v8",
      reportsDirectory: "coverage-js",
      reporter: ["text", "lcov"],
      include: [
        "modules/monitoring/templates/dashboard/**/*.js",
        "modules/monitoring/templates/analytics/**/*.js",
      ],
      thresholds: {
        perFile: true,
        lines: 90,
        statements: 90,
        branches: 68,
        functions: 83,
      },
    },
  },
});

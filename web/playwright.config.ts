import { defineConfig, devices } from "@playwright/test";

const PORT = 4173;
// BASE_URL=https://... runs the same tests against a deployed site (no local server).
const remote = process.env.BASE_URL;

export default defineConfig({
  testDir: "tests/e2e",
  timeout: 120_000,
  expect: { timeout: 60_000 },
  fullyParallel: false,
  workers: 1,
  reporter: [["list"], ["html", { open: "never" }]],
  use: { baseURL: remote ?? `http://localhost:${PORT}`, trace: "retain-on-failure" },
  // The production build (out/) served with the same COOP/COEP headers as Vercel.
  webServer: remote
    ? undefined
    : {
    command: `npx serve out -l ${PORT} -c ../serve.json --no-request-logging`,
    url: `http://localhost:${PORT}`,
    reuseExistingServer: false,
    timeout: 60_000,
  },
  projects: [
    { name: "chromium-wasm", grepInvert: /@webgpu|@shots/, use: { ...devices["Desktop Chrome"] } },
    {
      // Software WebGPU (SwiftShader) so the WebGPU code path is exercised without a GPU.
      name: "chromium-webgpu",
      grep: /@webgpu/,
      use: {
        ...devices["Desktop Chrome"],
        launchOptions: {
          args: ["--enable-unsafe-webgpu", "--enable-features=Vulkan", "--use-vulkan=swiftshader", "--use-webgpu-adapter=swiftshader"],
        },
      },
    },
    // README screenshots, only when asked for: npx playwright test --project=shots
    { name: "shots", grep: /@shots/, use: { ...devices["Desktop Chrome"] } },
  ],
});

import { expect, test } from "@playwright/test";
// Screenshots for the README (run on demand: npx playwright test shots --project=chromium-wasm).
test.use({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 1 });
for (const [name, path, wait] of [
  ["home", "/", "models-table"],
  ["detection", "/detection/", "export-json"],
  ["segmentation", "/segmentation/", "export-json"],
  ["classification", "/classification/", "export-json"],
] as const) {
  test(`shot ${name} @shots`, async ({ page }) => {
    await page.goto(path);
    await expect(page.getByTestId(wait)).toBeVisible();
    await page.waitForTimeout(500);
    await page.screenshot({ path: `../docs/screenshots/${name}.png`, fullPage: name === "home" });
  });
}
test("shot benchmark @shots", async ({ page }) => {
  await page.goto("/benchmark/");
  await page.getByTestId("runs-select").selectOption("10");
  await page.getByTestId("run-benchmark").click();
  await expect(page.getByTestId("benchmark-table").locator("tbody tr")).toHaveCount(4, { timeout: 110_000 });
  await page.screenshot({ path: "../docs/screenshots/benchmark.png", fullPage: true });
});

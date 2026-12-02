/**
 * Smoke test: every page loads, shows live data from the running backend, and is screenshotted
 * into docs/screenshots/. Uncaught page errors fail the test.
 */

import { expect, test, type Page } from "@playwright/test";

const SCREENSHOTS = "../docs/screenshots";

async function open(page: Page, path: string): Promise<string[]> {
  const errors: string[] = [];
  page.on("pageerror", (error) => errors.push(error.message));
  await page.goto(path);
  await expect(page.getByRole("status").filter({ hasText: "Live" })).toBeVisible();
  return errors;
}

async function capture(page: Page, name: string) {
  if (test.info().project.name !== "chromium") return; // documentation screenshots come from Chromium only
  // Scroll through the page once, so sections that animate in on scroll are revealed.
  await page.evaluate(async () => {
    for (let top = 0; top < document.body.scrollHeight; top += 500) {
      window.scrollTo(0, top);
      await new Promise((resolve) => setTimeout(resolve, 80));
    }
    window.scrollTo(0, 0);
  });
  await page.waitForTimeout(1200); // let entry animations settle
  await page.screenshot({ path: `${SCREENSHOTS}/${name}.png`, fullPage: true });
}

test("landing shows live benchmark numbers", async ({ page }) => {
  const errors = await open(page, "/");
  await expect(page.getByText(/high-risk cases brought to .* true risk or less: CausalTwin versus the strongest predictive baseline/)).toBeVisible();
  await expect(page.getByText(/times a predictive baseline made things worse than doing nothing/)).toBeVisible();
  await expect(page.getByText(/blamed vibration/)).toBeVisible();
  await capture(page, "01-landing");
  expect(errors).toEqual([]);
});

test("control room streams live data", async ({ page }) => {
  const errors = await open(page, "/control");
  const risk = page.getByTestId("risk-panel");
  await expect(risk.getByText("Simulator ground truth")).toBeVisible();
  await expect(risk.locator(".tabular").first()).toContainText("%");
  await expect(page.getByText("Live sensors")).toBeVisible();
  await expect(page.locator(".recharts-line-curve").first()).toBeVisible();
  await capture(page, "02-control-room");
  expect(errors).toEqual([]);
});

test("graph explorer renders the causal graph and edge evidence", async ({ page }) => {
  const errors = await open(page, "/graph");
  const canvas = page.getByTestId("graph-canvas");
  await expect(canvas.locator(".react-flow__node")).toHaveCount(11);
  await page.getByRole("radio", { name: "Overlay" }).click();
  await capture(page, "03-graph-explorer");
  await page.getByRole("radio", { name: "Causal" }).click();
  await canvas.locator(".react-flow__edge").first().click({ force: true });
  await expect(page.getByRole("dialog")).toBeVisible();
  expect(errors).toEqual([]);
});

test("graph explorer marks lever edges verified by intervention", async ({ page }) => {
  const errors = await open(page, "/graph");
  await expect(page.getByText(/verified by intervention \(\d+ lever edges/)).toBeVisible();
  const canvas = page.getByTestId("graph-canvas");
  const edge = canvas.getByTestId("rf__edge-causal:coolant_flow->coolant_temp");
  const section = page.getByTestId("intervention-evidence");
  // The graph redraws once when the first live data arrives; click again until the edge drawer opens.
  await expect(async () => {
    await edge.click({ force: true, timeout: 5_000 });
    await expect(section).toBeVisible({ timeout: 3_000 });
  }).toPass({ timeout: 30_000 });
  await expect(section.getByText("Verified by intervention")).toBeVisible();
  await expect(section.getByText(/clean setpoint changes of Coolant flow/i)).toBeVisible();
  expect(errors).toEqual([]);
});

test("what-if lab simulates a lever change", async ({ page }) => {
  const errors = await open(page, "/whatif");
  const slider = page.getByRole("slider", { name: /Coolant flow/ });
  await slider.focus();
  for (let index = 0; index < 25; index += 1) await page.keyboard.press("ArrowRight");
  await expect(page.getByText(/percentage points/).first()).toBeVisible();
  await capture(page, "04-whatif-lab");
  expect(errors).toEqual([]);
});

test("what-if lab shows a dose-response curve for every lever", async ({ page }) => {
  const errors = await open(page, "/whatif");
  const curves = page.getByTestId("dose-response");
  await expect(curves).toBeVisible();
  await expect(curves.getByText("Load pct")).toBeVisible();
  await expect(curves.getByText("Lube rate")).toBeVisible();
  await expect(curves.getByText(/target/).first()).toBeVisible();
  // A fresh simulation starts calm: no lever claims a minimum effective change.
  await expect(page.getByTestId("dose-no-change-needed")).toBeVisible();
  expect(errors).toEqual([]);
});

test("advisor shows a recommendation and the baseline", async ({ page }) => {
  const errors = await open(page, "/advisor");
  const card = page.getByTestId("recommendation-card");
  await expect(card.getByText("Predicted risk after")).toBeVisible();
  await expect(page.getByText("Predictive baselines for the same moment")).toBeVisible();
  // The baseline selector defaults to the main baseline (B3) and can switch to B1.
  const selector = page.getByRole("radiogroup", { name: "Baseline method" });
  await expect(selector.getByRole("radio", { name: /B3/ })).toHaveAttribute("aria-checked", "true");
  await selector.getByRole("radio", { name: /B1/ }).click();
  await expect(page.getByText("B1: naive SHAP", { exact: true })).toBeVisible();
  await expect(page.getByText(/Every evaluated option/)).toBeVisible();
  await capture(page, "05-advisor");
  expect(errors).toEqual([]);
});

test("benchmark shows results including losses", async ({ page }) => {
  const errors = await open(page, "/benchmark");
  await expect(page.getByRole("heading", { name: "Every case" })).toBeVisible();
  await expect(page.locator("tbody tr").first()).toBeVisible();
  await expect(page.getByText("Is the baseline fair?")).toBeVisible();
  await expect(page.getByRole("heading", { name: "Method comparison" })).toBeVisible();
  await expect(page.getByRole("region", { name: "Where predictive baselines did harm" })).toBeVisible();
  await capture(page, "06-benchmark");
  expect(errors).toEqual([]);
});

test("console shows the pipeline and log stream", async ({ page }) => {
  const errors = await open(page, "/console");
  await expect(page.getByText("Activity log")).toBeVisible();
  await expect(page.getByRole("log").locator("div").first()).toBeVisible();
  await expect(page.getByText("Model cards")).toBeVisible();
  await capture(page, "07-console");
  expect(errors).toEqual([]);
});

test("data page shows raw data and quality", async ({ page }) => {
  const errors = await open(page, "/data");
  await expect(page.getByRole("table", { name: /Recent simulated sensor rows/ })).toBeVisible();
  await expect(page.getByText("Data quality report")).toBeVisible();
  await capture(page, "08-data");
  expect(errors).toEqual([]);
});

test("every page fits a 1280 px laptop screen without horizontal scrolling", async ({ page }) => {
  await page.setViewportSize({ width: 1280, height: 800 });
  for (const path of ["/", "/control", "/graph", "/whatif", "/advisor", "/benchmark", "/console", "/data"]) {
    await page.goto(path);
    await expect(page.getByRole("status").filter({ hasText: "Live" })).toBeVisible();
    await page.waitForTimeout(800);
    const overflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
    expect(overflow, `horizontal overflow on ${path}`).toBeLessThanOrEqual(0);
  }
  await page.goto("/control");
  await page.waitForTimeout(1500);
  await page.screenshot({ path: `${SCREENSHOTS}/14-control-room-1280.png` });
});

test("low risk: the Advisor and the Graph Explorer have nothing to explain", async ({ page }) => {
  // A new page gets its own fresh simulation in normal operation, where the predicted risk is low.
  const errors = await open(page, "/advisor");
  await expect(page.getByTestId("recommendation-headline")).toContainText("No change is needed");
  const message = page.getByTestId("below-target-message").first();
  await expect(message).toContainText("Risk is below the target; nothing to explain right now");
  await expect(page.getByTestId("ineffective-hidden")).toBeVisible();
  await expect(page.getByText(/No action \(its model predicts low risk\)/).first()).toBeVisible();
  // The contributions are still available, folded.
  await page.getByRole("button", { name: "Show what contributes most anyway" }).first().click();
  await expect(page.getByRole("button", { name: "Show what contributes most anyway" }).first()).toHaveAttribute("aria-expanded", "true");
  await page.goto("/graph");
  await expect(page.getByRole("status").filter({ hasText: "Live" })).toBeVisible();
  await expect(page.getByTestId("below-target-message").first()).toContainText("nothing to explain right now");
  expect(errors).toEqual([]);
});

test("ask the twin answers from its own tools and shows how", async ({ page }) => {
  const errors = await open(page, "/");
  await page.getByRole("button", { name: "Ask the Twin" }).click();
  const panel = page.getByRole("dialog");
  await expect(panel.getByTestId("assistant-mode")).toBeVisible();
  await panel.getByRole("button", { name: "Is vibration a cause?" }).click();
  const answer = panel.getByTestId("assistant-answer").first();
  await expect(answer).toContainText("symptom");
  await answer.getByRole("button", { name: /How I got this/ }).click();
  await expect(answer.getByText(/edge_evidence\(/)).toBeVisible();
  expect(errors).toEqual([]);
});

test("the domain selector runs the same twin on a simulated cloud service", async ({ page }) => {
  // The same engine, optimizer and UI on a second domain, switched from the top bar.
  const errors = await open(page, "/control");
  const cloud = page.getByTestId("domain-toggle").getByRole("button", { name: "Cloud service" });
  await cloud.click();
  await expect(page.getByTestId("domain-toggle").getByRole("button", { name: "Cloud service" })).toHaveAttribute("aria-pressed", "true", {
    timeout: 90_000,
  });
  await expect(page.getByRole("status").filter({ hasText: "Live" })).toBeVisible();
  await expect(page.getByTestId("service-path")).toBeVisible();
  await expect(page.getByRole("button", { name: "Guided demo" })).toBeDisabled();
  await capture(page, "15-cloud-control-room");
  await page.goto("/graph");
  await expect(page.getByRole("status").filter({ hasText: "Live" })).toBeVisible();
  await expect(page.getByTestId("graph-canvas").locator(".react-flow__node")).toHaveCount(9);
  await page.goto("/advisor");
  await expect(page.getByTestId("recommendation-headline")).toBeVisible();
  await page.goto("/benchmark");
  await expect(page.getByTestId("cloud-results")).toBeVisible();
  await page.getByTestId("domain-toggle").getByRole("button", { name: "CNC spindle" }).click();
  await expect(page.getByTestId("domain-toggle").getByRole("button", { name: "CNC spindle" })).toHaveAttribute("aria-pressed", "true", {
    timeout: 90_000,
  });
  expect(errors).toEqual([]);
});

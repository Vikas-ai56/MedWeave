import { expect, test, type Page } from "@playwright/test";

const EMPTY_SESSION = { session: null, institutions: [], current_turn: null, turns: [], model: null, noise: null, events: [], database_exists: false };

/** No backend at all: every API call fails, as when the page is opened without `python -m observatory`. */
async function offline(page: Page) {
  await page.route("**/api/**", (route) => route.abort("connectionrefused"));
  await page.route("**/session/api/**", (route) => route.abort("connectionrefused"));
}

function collectErrors(page: Page): string[] {
  const errors: string[] = [];
  page.on("pageerror", (error) => errors.push(error.message));
  return errors;
}

test.beforeEach(async ({ page }) => {
  await page.addInitScript(() => localStorage.setItem("medweave.prefs", JSON.stringify({ motion: "reduced", theme: "night" })));
});

test("every area opens with its heading and without a script error", async ({ page }) => {
  const errors = collectErrors(page);
  await offline(page);
  const areas: [string, RegExp][] = [
    ["#/overview", /Four hospitals train one model/],
    ["#/training/image", /./],
    ["#/training/placement", /Why this provider\?/],
    ["#/training/boundary", /What crosses the boundary/],
    ["#/inference", /A diagnosis request, stage by stage/],
    ["#/inference/scheduler", /Urgent cases go to the front/],
    ["#/inference/measured", /Correct, fast inside a region/],
    ["#/resilience/quorum", /Any three voters can keep the record/],
    ["#/resilience/recover", /Kill the coordinator/],
    ["#/experiments", /What was measured, and what it means/],
    ["#/evidence", /Which distributed properties hold/],
    ["#/evidence/claims", /Every claim, with the files behind it/],
  ];
  for (const [hash, heading] of areas) {
    await page.goto(`/${hash}`);
    await expect(page.getByRole("heading", { level: 1 }).first()).toHaveText(heading);
  }
  expect(errors).toEqual([]);
});

test("without a backend the page says so and keeps recorded evidence labelled", async ({ page }) => {
  await offline(page);
  await page.goto("/#/overview");
  await expect(page.getByRole("link", { name: /Lab backend unreachable/ })).toBeVisible();
  await expect(page.getByText("Recorded · AWS").first()).toBeVisible();
  await page.goto("/#/resilience/cluster");
  await expect(page.getByRole("heading", { name: "The lab backend is not answering" })).toBeVisible();
  await expect(page.getByText("Live · this machine")).toHaveCount(0);
});

test("the session view never swaps to simulation on its own", async ({ page }) => {
  await offline(page);
  await page.goto("/#/training/session");
  await expect(page.getByText("The session API is not answering")).toBeVisible();
  await expect(page.getByText("Simulation", { exact: true }).first()).toBeVisible();
  await expect(page.getByText("Simulated: accuracy and loss are invented curves.")).toHaveCount(0);
});

test("an empty coordinator database offers the labelled simulation", async ({ page }) => {
  await page.route("**/api/**", (route) => route.abort("connectionrefused"));
  await page.route("**/session/api/dashboard", (route) => route.fulfill({ json: EMPTY_SESSION }));
  await page.goto("/#/training/session");
  await expect(page.getByText("No coordinator database yet")).toBeVisible();
  await page.getByRole("button", { name: "Show the simulation" }).click();
  await expect(page.getByText("Simulated: accuracy and loss are invented curves.")).toBeVisible();
  await expect(page.locator(".prov.simulation").first()).toBeVisible();
});

test("inference shows no prediction it did not receive", async ({ page }) => {
  await offline(page);
  await page.goto("/#/inference");
  await expect(page.getByText("research prototype, not for clinical use")).toBeVisible();
  await expect(page.getByRole("button", { name: "Send for a prediction" })).toBeDisabled();
  await expect(page.getByText("Prediction not available here")).toBeVisible();
});

test("the guided demo steps through views and starts nothing", async ({ page }) => {
  const writes: string[] = [];
  page.on("request", (request) => {
    if (request.method() !== "GET") writes.push(`${request.method()} ${request.url()}`);
  });
  await offline(page);
  await page.goto("/#/evidence");
  await page.getByRole("button", { name: /Guided demo/ }).click();
  await page.getByRole("button", { name: /Quick tour/ }).click();
  await expect(page).toHaveURL(/#\/overview/);
  await expect(page.getByText("Step 1 of 7")).toBeVisible();
  await page.getByRole("button", { name: "Next step" }).click();
  await expect(page.getByText("Step 2 of 7")).toBeVisible();
  await expect(page).toHaveURL(/#\/training\/image/);
  await page.keyboard.press("Escape");
  await expect(page.getByText("Step 2 of 7")).toHaveCount(0);
  expect(writes).toEqual([]);
});

test("the overview round selector drives the status strip", async ({ page }) => {
  await offline(page);
  await page.goto("/#/overview");
  await page.getByRole("button", { name: "Round 3" }).click();
  await expect(page.getByLabel("Status")).toContainText("3 / 5");
  await expect(page.getByLabel("Status")).toContainText("v2 → v3");
  await page.getByRole("button", { name: "Publication" }).click();
  await expect(page.getByLabel("Status")).toContainText("v3 published");
});

test("claims export as CSV and open their evidence", async ({ page }) => {
  await offline(page);
  await page.goto("/#/evidence/claims");
  const download = page.waitForEvent("download");
  await page.getByRole("button", { name: "CSV" }).click();
  expect((await download).suggestedFilename()).toMatch(/\.csv$/);
  await page.getByRole("button", { name: /CL-01/ }).click();
  await expect(page.getByRole("dialog")).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(page.getByRole("dialog")).toHaveCount(0);
});

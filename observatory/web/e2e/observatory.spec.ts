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

const host = (site: string, name: string, region: string, member: string, units: Record<string, string>) => ({
  site,
  name,
  region,
  role: site === "witness-w" ? "witness" : "hospital",
  ec2: "running",
  reachable: true,
  units,
  etcd: { answering: true, member, leader: "hospital-c", raft_term: 8, raft_index: 68, version: "3.6.17", members: 5 },
});
const HOSPITAL_UNITS = { etcd: "active", "site-agent": "active", "inference-worker": "active", inference: "active", "control-plane": "inactive" };
const CLOUD = {
  enabled: true,
  at: 1,
  age_s: 4,
  hourly_usd: 0.8101,
  leader: "hospital-c",
  leaders_seen: ["hospital-c"],
  hosts: [
    host("inst-1", "medweave-mumbai-node-01", "ap-south-1", "hospital-a", { ...HOSPITAL_UNITS, "control-plane": "active" }),
    host("inst-2", "medweave-singapore-node-01", "ap-southeast-1", "hospital-b", HOSPITAL_UNITS),
    host("inst-3", "medweave-tokyo-node-01", "ap-northeast-1", "hospital-c", HOSPITAL_UNITS),
    host("inst-4", "medweave-sydney-node-02", "ap-southeast-2", "hospital-d", HOSPITAL_UNITS),
    host("witness-w", "medweave-seoul-witness-01", "ap-northeast-2", "witness-w", { etcd: "active" }),
  ],
  record: { namespaces: [{ namespace: "aws-full-4r", epoch: "1", coordinator: null, runs: [{ run: "aws-full-4r-20261212-01", latest_version: 1 }] }] },
};

test("cloud mode shows the five AWS hosts read by the backend", async ({ page }) => {
  await offline(page);
  await page.route("**/api/cloud", (route) => route.fulfill({ json: CLOUD }));
  await page.goto("/#/overview");
  await page.getByRole("link", { name: "AWS · 5/5 up" }).click();
  await expect(page).toHaveURL(/#\/resilience\/aws/);
  await expect(page.getByText("Live · cloud")).toBeVisible();
  await expect(page.getByLabel("AWS hosts").locator(".site-card")).toHaveCount(5);
  await expect(page.getByText("Raft leader, term 8")).toBeVisible();
  await expect(page.getByRole("cell", { name: "aws-full-4r-20261212-01" })).toBeVisible();
  await expect(page.getByText("nobody holds the lease")).toBeVisible();
});

test("without --cloud the AWS view says how to turn it on and no chip appears", async ({ page }) => {
  await offline(page);
  await page.route("**/api/cloud", (route) => route.fulfill({ json: { enabled: false } }));
  await page.goto("/#/resilience/aws");
  await expect(page.getByRole("heading", { name: "Cloud reading is off" })).toBeVisible();
  await expect(page.getByRole("link", { name: /^AWS ·/ })).toHaveCount(0);
  await expect(page.getByText("Live · cloud")).toHaveCount(0);
});

test("with the cloud connected, a prediction comes back and is checked against the ground truth", async ({ page }) => {
  const asked: unknown[] = [];
  await offline(page);
  await page.route("**/api/cloud", (route) => route.fulfill({ json: CLOUD }));
  await page.route("**/api/cloud/infer", async (route) => {
    asked.push(route.request().postDataJSON());
    await route.fulfill({
      json: {
        test_index: 35,
        prediction: "debris",
        confidence: 0.8369,
        probabilities: [
          { label: "debris", prob: 0.8369 },
          { label: "cancer-associated stroma", prob: 0.15 },
        ],
        entry_node: "mumbai",
        served_by: "mumbai",
        forwarded: false,
        request_class: "routine",
        release_id: "852e3c4a7092",
        total_ms: 6.49,
        head_ms: 1.2,
        rpc_ms: 4.1,
        tail_ms: 1.0,
        roundtrip_ms: 1605,
      },
    });
  });
  await page.goto("/#/inference");
  await page.getByRole("button", { name: "cancer-associated stroma" }).click();
  await page.getByRole("button", { name: "Send for a prediction" }).click();
  await expect(page.getByText("Live · cloud")).toBeVisible();
  await expect(page.locator(".req-result b")).toHaveText("debris");
  await expect(page.getByText("ground truth: cancer-associated stroma")).toBeVisible();
  expect(asked).toEqual([{ test_index: 35, request_class: "urgent" }]);
});

// Run against a disposable database; browser flows create two fixture accounts.
// PLAYWRIGHT_MODULE can point to a temporary installation's index.mjs.
import assert from "node:assert/strict";
import { writeFileSync } from "node:fs";
import { randomUUID } from "node:crypto";
const { chromium } = await import(process.env.PLAYWRIGHT_MODULE ?? "playwright");
const app = process.env.SMOKE_FRONTEND_URL ?? "http://localhost:3000";
const api = process.env.SMOKE_API_URL ?? "http://localhost:8000";
const password = "BrowserBoundaryFixture2026!";
const emails = [0, 1].map(() => `browser-boundary-${randomUUID()}@example.com`);
const checks = [];
const browser = await chromium.launch({ headless: true });
const owner = await browser.newContext();
const foreign = await browser.newContext();
const page = await owner.newPage();
const otherPage = await foreign.newPage();
let projectId;
async function check(name, action) { await action(); checks.push(name); console.log(`PASS ${name}`); }
async function login(context, email) {
  const response = await context.request.post(`${api}/api/v1/auth/login`, {
    headers: { Origin: app }, data: { email, password },
  });
  assert.equal(response.status(), 200);
}
async function ready(path, locator) {
  await page.goto(app + path);
  await locator.waitFor({ state: "visible" });
}
try {
  await check("public research landing page has no private workspace link", async () => {
    await page.goto(app);
    assert.equal(await page.getByRole("link", { name: /Explore the framework/ }).count(), 2);
    assert.equal(await page.getByRole("link", { name: "Sign in", exact: true }).count(), 1);
    assert.equal(await page.getByRole("link", { name: "Open workspace", exact: true }).count(), 0);
  });
  for (const path of ["/projects", "/projects/new", "/account", "/research/llm-guidance-study", `/projects/${randomUUID()}/models`, `/projects/${randomUUID()}.svg`]) {
    await check(`signed-out route ${path.replace(/[a-f0-9-]{36}/g, "UUID")}`, async () => {
      await page.goto(app + path);
      const url = new URL(page.url());
      assert.equal(url.pathname, "/login");
      assert.equal(url.searchParams.get("next"), path);
      assert.equal(await page.getByLabel("Email", { exact: true }).count(), 1);
    });
  }
  await check("registration preserves return path and requires sign-in", async () => {
    await page.goto(`${app}/register?next=${encodeURIComponent("/projects/new?from=smoke")}`);
    await page.getByLabel("Email", { exact: true }).fill(emails[0]);
    await page.getByLabel("Password", { exact: true }).fill(password);
    await page.getByLabel("Password", { exact: true }).press("Enter");
    await page.waitForURL(/\/login\?/);
    await page.getByText("Account created. Sign in to get started.", { exact: true }).waitFor();
    assert.equal(new URL(page.url()).searchParams.get("next"), "/projects/new?from=smoke");
  });
  await check("keyboard login safely returns to requested application page", async () => {
    await page.getByLabel("Email", { exact: true }).fill(emails[0]);
    await page.getByLabel("Password", { exact: true }).fill(password);
    await page.getByLabel("Password", { exact: true }).press("Enter");
    await page.waitForURL(`${app}/projects/new?from=smoke`);
    await page.locator("#name").waitFor();
  });
  await check("signed-in landing page links to the existing workspace", async () => {
    await page.goto(app);
    await page.getByRole("link", { name: "Open workspace", exact: true }).waitFor();
    assert.equal(await page.getByRole("link", { name: "Sign in", exact: true }).count(), 0);
    assert.equal(await page.getByRole("link", { name: "Open workspace", exact: true }).count(), 1);
  });
  await check("cookie is HttpOnly and absent from JavaScript", async () => {
    const cookie = (await owner.cookies()).find(value => value.name === "evomind_access_token");
    assert.ok(cookie?.httpOnly);
    assert.equal(cookie.sameSite, "Lax");
    assert.equal((await page.evaluate(() => document.cookie)).includes("evomind_access_token"), false);
  });
  await check("owner can create and open project", async () => {
    const response = await owner.request.post(`${api}/api/v1/projects`, {
      headers: { Origin: app }, data: { name: "Browser boundary fixture", description: "Temporary security test" },
    });
    assert.equal(response.status(), 201);
    projectId = (await response.json()).id;
    const route = await page.goto(`${app}/projects/${projectId}`);
    assert.equal(route.status(), 200);
    await page.getByRole("heading", { name: "Browser boundary fixture", exact: true }).waitFor();
    assert.match(route.headers()["cache-control"], /no-store/);
  });
  await check("one client session check per private navigation", async () => {
    let calls = 0;
    const observe = request => { if (request.url() === `${api}/api/v1/auth/me`) calls++; };
    page.on("request", observe);
    await ready("/projects", page.getByRole("link", { name: /Create New Project/ }));
    assert.equal(calls, 1);
    page.off("request", observe);
  });
  await check("external and protocol-relative return URLs cannot redirect", async () => {
    for (const unsafe of ["https://evil.example", "//evil.example", "/\\evil.example", "/%2fevil.example"]) {
      await page.goto(`${app}/login?next=${encodeURIComponent(unsafe)}`);
      assert.equal(new URL(page.url()).origin, app);
      assert.equal(new URL(page.url()).pathname, "/projects");
    }
  });
  await check("already signed-in registration redirects to projects", async () => {
    await page.goto(`${app}/register`);
    assert.equal(new URL(page.url()).pathname, "/projects");
  });
  await check("second user cannot access owner project or exports", async () => {
    const response = await foreign.request.post(`${api}/api/v1/auth/register`, {
      headers: { Origin: app }, data: { email: emails[1], password },
    });
    assert.equal(response.status(), 201);
    await login(foreign, emails[1]);
    for (const suffix of ["", "/datasets", "/experiments", "/evolution-runs", "/model-registry", "/report", "/report/export"]) {
      assert.equal((await foreign.request.get(`${api}/api/v1/projects/${projectId}${suffix}`)).status(), 404);
    }
    const route = await otherPage.goto(`${app}/projects/${projectId}`);
    assert.equal(route.status(), 404);
    await otherPage.getByRole("heading", { name: "Page not found", exact: true }).waitFor();
  });
  const secondOwnerTab = await owner.newPage();
  await secondOwnerTab.goto(app + "/account");
  await secondOwnerTab.getByRole("button", { name: "Sign Out", exact: true }).waitFor();
  await check("logout returns public home and Back cannot restore private state", async () => {
    await ready("/account", page.getByRole("button", { name: "Sign Out", exact: true }));
    await page.getByRole("button", { name: "Sign Out", exact: true }).click();
    await page.waitForURL(app + "/");
    await page.getByRole("link", { name: "Sign in", exact: true }).waitFor();
    assert.equal(await page.getByRole("link", { name: "Open workspace", exact: true }).count(), 0);
    assert.equal((await owner.cookies()).some(value => value.name === "evomind_access_token"), false);
    await page.goBack();
    await page.waitForURL(/\/login\?/);
    assert.equal(await page.getByText(emails[0], { exact: true }).count(), 0);
    await page.goto(app + "/projects");
    assert.equal(new URL(page.url()).pathname, "/login");
  });
  await check("logout clears private UI in another tab", async () => {
    await secondOwnerTab.waitForURL(app + "/");
    await secondOwnerTab.getByRole("link", { name: "Sign in", exact: true }).waitFor();
    await secondOwnerTab.close();
  });
  await check("private API 401 gives session-expired UX", async () => {
    await login(owner, emails[0]);
    await ready("/projects/new", page.locator("#name"));
    await page.locator("#name").fill("Should never be created");
    await owner.clearCookies();
    await page.getByRole("button", { name: "Next →", exact: true }).click();
    await page.waitForURL(/\/login\?/);
    await page.getByText("Your session has expired. Sign in again.", { exact: true }).waitFor();
    assert.equal(new URL(page.url()).searchParams.get("next"), "/projects/new");
  });
  await check("client-cached navigation still verifies session", async () => {
    await login(owner, emails[0]);
    await ready("/projects/new", page.locator("#name"));
    await page.getByRole("link", { name: "Cancel", exact: true }).click();
    await page.getByRole("link", { name: /Create New Project/ }).waitFor();
    await owner.clearCookies();
    await page.getByRole("link", { name: /Create New Project/ }).click();
    await page.waitForURL(/\/login\?/);
    assert.equal(await page.locator("#name").count(), 0);
  });
  await check("forged cookie rejects route and shows calm notice", async () => {
    await owner.addCookies([{ name: "evomind_access_token", value: "invalid", url: app, httpOnly: true, sameSite: "Lax" }]);
    await page.goto(app + "/account");
    assert.equal(new URL(page.url()).pathname, "/login");
    await page.getByText("Your session has expired. Sign in again.", { exact: true }).waitFor();
    if (process.env.SMOKE_SCREENSHOT) await page.screenshot({ path: process.env.SMOKE_SCREENSHOT });
  });
  console.log(JSON.stringify({ passed: checks.length }));
} finally {
  if (process.env.SMOKE_FIXTURE_RECORD) writeFileSync(process.env.SMOKE_FIXTURE_RECORD, JSON.stringify({ emails, projectId }));
  if (projectId) {
    await login(owner, emails[0]);
    const response = await owner.request.delete(`${api}/api/v1/projects/${projectId}`, { headers: { Origin: app } });
    assert.equal(response.status(), 204);
  }
  await browser.close();
}

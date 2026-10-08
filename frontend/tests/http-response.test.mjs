import assert from "node:assert/strict";
import { test } from "node:test";
import { readFileSync } from "node:fs";
import ts from "typescript";

function moduleUrl(path, imports = {}) {
  let source = readFileSync(new URL(path, import.meta.url), "utf8");
  for (const [specifier, url] of Object.entries(imports)) {
    source = source.replace(`"${specifier}"`, JSON.stringify(url));
  }
  const js = ts.transpileModule(source, {
    compilerOptions: { module: ts.ModuleKind.ESNext },
  }).outputText;
  return `data:text/javascript;base64,${Buffer.from(js).toString("base64")}`;
}
const { apiFetch, parseJsonResponse } = await import(moduleUrl("../lib/http.ts", {
  "./auth-navigation": moduleUrl("../lib/auth-navigation.ts"),
  "./session-events": moduleUrl("../lib/session-events.ts"),
}));
class DomainError extends Error {
  constructor(status, message) { super(message); this.status = status; }
}
const parse = response => parseJsonResponse(response,
  (status, message) => new DomainError(status, message), "Unavailable");

test("successful payload retains its complete API shape", async () => {
  const payload = { validation_metrics: { f1_macro: 0.8 }, final_test_metrics: { f1_macro: 0.6 } };
  assert.deepEqual(await parse(Response.json(payload)), payload);
});
test("unparseable successful payload preserves tolerant null result", async () => {
  assert.equal(await parse(new Response("not JSON")), null);
});
test("API string detail and domain status survive the shared parser", async () => {
  await assert.rejects(parse(Response.json({ detail: "Project not found." }, { status: 404 })),
    error => error instanceof DomainError && error.status === 404 && error.message === "Project not found.");
});
test("non-JSON server errors use the safe domain fallback", async () => {
  await assert.rejects(parse(new Response("<html>server diagnostic</html>", { status: 500 })),
    error => error instanceof DomainError && error.status === 500 && error.message === "Unavailable");
});
test("structured server errors retain the original generic fallback policy", async () => {
  await assert.rejects(parse(Response.json({ detail: [{ msg: "Invalid field" }] }, { status: 422 })),
    error => error instanceof DomainError && error.status === 422 && error.message === "Unavailable");
});
test("empty string detail preserves the existing HTTP parser policy", async () => {
  await assert.rejects(parse(Response.json({ detail: "" }, { status: 409 })),
    error => error instanceof DomainError && error.status === 409 && error.message === "");
});

test("authenticated fetch owns credentials and cache policy", async () => {
  const originalFetch = globalThis.fetch;
  try {
    globalThis.fetch = async (input, init) => {
      assert.equal(input, "https://api.example/projects");
      assert.equal(init.credentials, "include");
      assert.equal(init.cache, "no-store");
      assert.equal(init.method, "POST");
      return Response.json({ id: "project" });
    };
    assert.equal((await apiFetch("https://api.example/projects", {
      credentials: "omit", cache: "force-cache", method: "POST",
    })).status, 200);
  } finally { globalThis.fetch = originalFetch; }
});
test("401 expires the session and throws before callers receive a response", async () => {
  const originalFetch = globalThis.fetch;
  const originalWindow = globalThis.window;
  let destination;
  try {
    globalThis.fetch = async () => new Response(null, { status: 401 });
    globalThis.window = { location: {
      pathname: "/projects/owned", search: "?tab=models",
      replace: url => { destination = url; },
    } };
    await assert.rejects(apiFetch("https://api.example/projects"),
      { message: "Your session has expired. Sign in again." });
    const url = new URL(destination, "https://app.example");
    assert.equal(url.pathname, "/login");
    assert.equal(url.searchParams.get("next"), "/projects/owned?tab=models");
    assert.equal(url.searchParams.get("reason"), "expired");
  } finally {
    globalThis.fetch = originalFetch;
    if (originalWindow === undefined) delete globalThis.window;
    else globalThis.window = originalWindow;
  }
});

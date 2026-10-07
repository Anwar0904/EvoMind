import assert from "node:assert/strict";
import { test } from "node:test";
import { readFileSync } from "node:fs";
import ts from "typescript";
const source = readFileSync(new URL("../lib/auth-navigation.ts", import.meta.url), "utf8");
const js = ts.transpileModule(source, { compilerOptions: { module: ts.ModuleKind.ESNext } }).outputText;
const { safeReturnTo, loginDestination } = await import(`data:text/javascript;base64,${Buffer.from(js).toString("base64")}`);

for (const unsafe of [null, "", "https://evil.example", "//evil.example", "/\\evil.example", "/%2fevil.example", "/%5cevil.example", "/\nevil.example", "/%0aevil.example", "/login", "/register", "/%zz"]) {
  test(`unsafe redirect ${JSON.stringify(unsafe)}`, () => assert.equal(safeReturnTo(unsafe), "/projects"));
}
for (const path of ["/projects", "/projects/abc/models", "/projects?sort=new#recent", "/research/llm-guidance-study"]) {
  test(`safe return ${path}`, () => assert.equal(safeReturnTo(path), path));
}
test("session expiry preserves safe return", () => {
  const url = new URL(loginDestination("/projects/abc?sort=recent", true), "https://app.example");
  assert.equal(url.pathname, "/login");
  assert.equal(url.searchParams.get("next"), "/projects/abc?sort=recent");
  assert.equal(url.searchParams.get("reason"), "expired");
});

import { NextRequest, NextResponse } from "next/server";
import { AUTH_COOKIE_NAME, INTERNAL_API_URL, verifySession } from "./lib/session";
import { loginDestination, safeReturnTo } from "./lib/auth-navigation";

function privateRedirect(request: NextRequest, destination: string) {
  const response = NextResponse.redirect(new URL(destination, request.url));
  response.headers.set("Cache-Control", "no-store");
  return response;
}

export async function proxy(request: NextRequest) {
  const path = request.nextUrl.pathname;
  const publicPage = ["/", "/login", "/register"].includes(path);
  const token = request.cookies.get(AUTH_COOKIE_NAME)?.value;
  let user = null;
  // Home derives its session in a Server Component. Private pages and auth
  // forms verify before rendering; every API independently authorizes again.
  if (path !== "/" && token) {
    try { user = await verifySession(token); }
    catch {
      return new NextResponse("EvoMind is temporarily unavailable. Please try again.", {
        status: 503, headers: { "Cache-Control": "no-store" },
      });
    }
  }
  if (!publicPage && !user) {
    return privateRedirect(request, loginDestination(path + request.nextUrl.search, Boolean(token)));
  }
  if ((path === "/login" || path === "/register") && user) {
    return privateRedirect(request, safeReturnTo(request.nextUrl.searchParams.get("next")));
  }
  if (user && token && path.startsWith("/projects/") && path.split("/")[2] !== "new") {
    const id = path.split("/")[2];
    let missing = !/^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i.test(id);
    if (!missing) {
      try {
        const project = await fetch(`${INTERNAL_API_URL}/api/v1/projects/${id}`, {
          headers: { Cookie: `${AUTH_COOKIE_NAME}=${encodeURIComponent(token)}` },
          cache: "no-store", signal: AbortSignal.timeout(5000),
        });
        if (project.status === 401) return privateRedirect(request, loginDestination(path + request.nextUrl.search, true));
        missing = project.status === 404;
        if (!project.ok && !missing) throw new Error("Project service unavailable");
      } catch {
        return new NextResponse("EvoMind is temporarily unavailable. Please try again.", { status: 503, headers: { "Cache-Control": "no-store" } });
      }
    }
    if (missing) {
      // Decide before Next starts streaming: a later notFound() can retain 200.
      return new NextResponse(`<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Page not found | EvoMind</title><body style="margin:0;background:#070b16;color:#fff;font-family:system-ui"><main style="min-height:100vh;display:grid;place-items:center;padding:24px;box-sizing:border-box"><section style="max-width:400px;border:1px solid #24263c;border-radius:16px;padding:32px"><p style="color:#c4b5fd">EvoMind · 404</p><h1>Page not found</h1><p style="color:#94a3b8;line-height:1.6">This page is unavailable or you do not have access.</p><a href="/projects" style="color:#c4b5fd;display:inline-block;margin-top:16px">View Projects →</a></section></main></body></html>`, {
        status: 404, headers: { "Content-Type": "text/html; charset=utf-8", "Cache-Control": "no-store" },
      });
    }
  }
  const response = NextResponse.next();
  response.headers.set("Cache-Control", "private, no-store, max-age=0");
  return response;
}

export const config = {
  matcher: ["/((?!api(?:/|$)|_next/static|_next/image|favicon\\.ico$).*)"],
};

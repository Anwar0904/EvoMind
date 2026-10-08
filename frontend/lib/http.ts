import { loginDestination } from "./auth-navigation";
import { notifySessionEnd } from "./session-events";

export async function apiFetch(input: RequestInfo | URL, init: RequestInit = {}): Promise<Response> {
  const response = await fetch(input, { ...init, credentials: "include", cache: "no-store" });
  if (response.status === 401 && typeof window !== "undefined") {
    // A full navigation discards user state and the Next client router cache.
    notifySessionEnd("expired");
    window.location.replace(loginDestination(window.location.pathname + window.location.search, true));
    throw new Error("Your session has expired. Sign in again.");
  }
  return response;
}

export async function parseJsonResponse<T>(
  response: Response,
  createError: (status: number, message: string) => Error,
  fallback: string,
): Promise<T> {
  const data = await response.json().catch(() => null);
  if (!response.ok) {
    throw createError(response.status,
      typeof data?.detail === "string" ? data.detail : fallback);
  }
  return data as T;
}

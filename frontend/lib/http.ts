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

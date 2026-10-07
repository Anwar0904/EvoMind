import "server-only";
import { cookies } from "next/headers";
import { cache } from "react";
import type { User } from "./api";

export const AUTH_COOKIE_NAME = process.env.AUTH_COOKIE_NAME ?? "evomind_access_token";
export const INTERNAL_API_URL = process.env.API_INTERNAL_URL ?? process.env.NEXT_PUBLIC_API_BASE_URL ?? "http://localhost:8000";

export async function verifySession(token: string): Promise<User | null> {
  const response = await fetch(`${INTERNAL_API_URL}/api/v1/auth/me`, {
    headers: { Cookie: `${AUTH_COOKIE_NAME}=${encodeURIComponent(token)}` },
    cache: "no-store", signal: AbortSignal.timeout(5000),
  });
  if (response.status === 401) return null;
  if (!response.ok) throw new Error("Session service unavailable");
  return response.json();
}

export const getSession = cache(async (): Promise<User | null> => {
  const token = (await cookies()).get(AUTH_COOKIE_NAME)?.value;
  return token ? verifySession(token) : null;
});

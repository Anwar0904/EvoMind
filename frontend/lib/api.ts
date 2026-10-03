export const API_BASE_URL =
  process.env.NEXT_PUBLIC_API_BASE_URL ??
  "http://localhost:8000";

export type User = {
  id: string;
  email: string;
  created_at: string;
};
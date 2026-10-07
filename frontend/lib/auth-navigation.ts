export function safeReturnTo(value: string | null | undefined): string {
  if (!value || !value.startsWith("/") || value.startsWith("//") || /[\\\u0000-\u0020\u007f]/.test(value)) return "/projects";
  try {
    const decoded = decodeURIComponent(value);
    if (decoded.startsWith("//") || /[\\\u0000-\u0020\u007f]/.test(decoded)) return "/projects";
    const url = new URL(value, "https://evomind.invalid");
    if (url.origin !== "https://evomind.invalid" || ["/login", "/register"].includes(url.pathname)) return "/projects";
    return `${url.pathname}${url.search}${url.hash}`;
  } catch { return "/projects"; }
}

export function loginDestination(path: string, expired = false): string {
  const query = new URLSearchParams({ next: safeReturnTo(path) });
  if (expired) query.set("reason", "expired");
  return `/login?${query}`;
}

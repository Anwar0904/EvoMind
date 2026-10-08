/**
 * Turns an API `detail` value into a readable message.
 * Handles plain strings and FastAPI validation arrays ([{ msg }, ...]).
 */
export function getErrorMessage(detail: unknown, fallback: string): string {
  if (typeof detail === "string" && detail.trim()) {
    return detail;
  }

  if (Array.isArray(detail)) {
    const messages = detail
      .map((item) => {
        const msg = (item as { msg?: unknown } | null)?.msg;
        return typeof msg === "string" ? msg : null;
      })
      .filter((msg): msg is string => Boolean(msg));

    if (messages.length > 0) {
      return messages.join(" ");
    }
  }

  return fallback;
}

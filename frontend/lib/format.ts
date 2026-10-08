export function formatBytes(bytes: number): string {
  if (bytes < 1024) {
    return `${bytes} B`;
  }

  if (bytes < 1024 * 1024) {
    return `${(bytes / 1024).toFixed(1)} KB`;
  }

  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export function formatMetric(value: number | null | undefined, fallback = "—"): string {
  return value == null ? fallback : value.toFixed(4);
}

export function formatDateTime(value: string): string {
  return new Date(value).toLocaleString();
}

export function formatEvidenceValue(value: unknown): string {
  return value === undefined ? "—" : value === null ? "None" :
    typeof value === "object" ? JSON.stringify(value) : String(value);
}

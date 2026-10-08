export const stopLabel = (reason: string | null) => ({
  max_generations: "Completed normally · generation limit",
  max_evaluations: "Completed by evaluation budget",
  search_timeout: "Completed by time budget",
}[reason ?? ""] ?? reason ?? "—");

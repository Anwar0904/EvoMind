type HealthResponse={
  status: string;
  service: string;
}

async function getApiHealth(): Promise<HealthResponse | null> {
  const apiBaseUrl=process.env.API_BASE_URL ?? "http://127.0.0.1:8000";
  try {
    const response=await fetch(`${apiBaseUrl}/api/v1/health`,{cache:"no-store"})
    if (!response.ok){
      return null;
    }
    return response.json();
  } catch {
    return null;
  }
  
}
export default async function Home() {
  const health = await getApiHealth();

  return (
    <main className="flex min-h-screen items-center justify-center p-6">
      <div className="w-full max-w-2xl space-y-6">
        <div>
          <p className="text-sm text-gray-500">EvoMind</p>

          <h1 className="text-4xl font-semibold tracking-tight">
            Web & Systems Foundation
          </h1>

          <p className="mt-3 text-gray-600">
            LLM-guided evolutionary machine learning pipeline discovery
            and optimization.
          </p>
        </div>

        <div className="rounded-xl border p-5">
          <h2 className="font-medium">API Status</h2>

          <div className="mt-3">
            {health ? (
              <div>
                <p className="font-medium">Connected</p>
                <p className="text-sm text-gray-600">
                  {health.service} — {health.status}
                </p>
              </div>
            ) : (
              <div>
                <p className="font-medium">Disconnected</p>
                <p className="text-sm text-gray-600">
                  EvoMind API could not be reached.
                </p>
              </div>
            )}
          </div>
        </div>
      </div>
    </main>
  );
}

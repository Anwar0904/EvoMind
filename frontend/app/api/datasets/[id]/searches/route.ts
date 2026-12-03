import { proxyDataset } from '@/lib/dataset-proxy';
export const runtime = 'nodejs';
export async function POST(request: Request, context: { params: Promise<{ id: string }> }) {
  const { id } = await context.params;
  return proxyDataset(request, 'search', id);
}

import { proxyDataset } from '@/lib/dataset-proxy';
export const runtime = 'nodejs';
export const maxDuration = 150;
export async function GET(request: Request, context: { params: Promise<{ id: string }> }) {
  const { id } = await context.params;
  return proxyDataset(request, 'export-status', id);
}
export async function POST(request: Request, context: { params: Promise<{ id: string }> }) {
  const { id } = await context.params;
  return proxyDataset(request, 'export-start', id);
}

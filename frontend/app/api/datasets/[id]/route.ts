import { proxyDataset } from '@/lib/dataset-proxy';
export const runtime = 'nodejs';
export async function DELETE(request: Request, context: { params: Promise<{ id: string }> }) {
  const { id } = await context.params;
  return proxyDataset(request, 'delete', id);
}

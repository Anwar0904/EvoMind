import { proxyDataset } from '@/lib/dataset-proxy';
export const runtime = 'nodejs';
export async function POST(request: Request) {
  return proxyDataset(request, 'upload');
}

export const API_BASE_URL =
  process.env.NEXT_PUBLIC_API_BASE_URL ??
  "http://localhost:8000";

export type User = {
  id: string;
  email: string;
  created_at: string;
};

export type Project = {
  id: string;
  owner_id: string;
  name: string;
  description: string | null;
  status: string;
  created_at: string;
  updated_at: string;
};


export type DatasetVersion = {
  id: string;
  dataset_id: string;
  version_number: number;
  original_filename: string;
  sha256: string;
  size_bytes: number;
  row_count: number;
  column_count: number;
  status: string;
  created_at: string;
};

export type Dataset = {
  id: string;
  project_id: string;
  name: string;
  created_at: string;

  latest_version: DatasetVersion | null;

  version_count: number;
};

export type DatasetDetail = Dataset & {
  versions: DatasetVersion[];
};
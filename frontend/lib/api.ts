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

export type DatasetColumnProfile = {
  name: string;
  dtype: string;
  observed_count: number;
  unique_observed_count: number;
};

export type MissingValueProfile = {
  count: number;
  percentage: number;
};

export type DatasetSchemaProfile = {
  numeric_columns: string[];
  categorical_columns: string[];
  boolean_columns: string[];
  datetime_columns: string[];
  unsupported_columns: string[];
};

export type DatasetQualityProfile = {
  missing_values: Record<string, MissingValueProfile>;
  duplicate_rows: number;
  constant_columns: string[];
  all_missing_columns: string[];
};

export type DatasetAnalysis = {
  schema_version: string;
  row_count: number;
  column_count: number;
  schema: DatasetSchemaProfile;
  quality: DatasetQualityProfile;
  columns: DatasetColumnProfile[];
};
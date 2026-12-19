/** Mirrors `backend/app/schemas.py`. */

export interface Session {
  /** Whether this server asks for a password at all. */
  required: boolean;
  signed_in: boolean;
}

export interface AppInfo {
  models: string[];
  extensions: string[];
  max_upload_mb: number;
  /** Larger files must be sent in parts of at most this size. */
  upload_part_bytes: number | null;
  ocr_available: boolean;
}

export interface Document {
  id: string;
  name: string;
  extension: string;
  size: number;
  status: "queued" | "processing" | "ready" | "failed";
  error: string | null;
  page_count: number;
  chunk_count: number;
  created_at: string;
}

export interface Column {
  name: string;
  type: "number" | "date" | "text";
}

export type Row = (string | number | boolean | null)[];

export interface TablePreview {
  name: string;
  row_count: number;
  columns: Column[];
  rows: Row[];
}

/** Rows computed from spreadsheets, with the SQL that produced them. */
export interface QueryResult {
  sql: string;
  columns: Column[];
  rows: Row[];
  truncated: boolean;
}

/** Evidence for an answer: a passage, or a calculation when `query` is set. */
export interface Source {
  index: number;
  document_id: string;
  document_name: string;
  page: number | null;
  text: string;
  query?: QueryResult | null;
}

export interface Message {
  id: number;
  role: "user" | "assistant";
  content: string;
  sources: Source[];
  created_at: string;
}

export interface Conversation {
  id: string;
  title: string;
  /** null searches every document. */
  document_ids: string[] | null;
  created_at: string;
  updated_at: string;
}

export interface ConversationDetail extends Conversation {
  messages: Message[];
}

/** What is being done before an answer can be written. */
export interface Progress {
  stage: "calculating" | "searching";
  searches: string[];
}

export type AnswerEvent =
  | { event: "status"; data: Progress }
  /** Another model is answering because the chosen one is at its limit. */
  | { event: "notice"; data: { model: string } }
  /** Questions to ask next. */
  | { event: "next"; data: string[] }
  | { event: "sources"; data: Source[] }
  | { event: "token"; data: string }
  | { event: "done"; data: Message }
  /** The end of something that is not saved as a message. */
  | { event: "end"; data: null }
  | { event: "error"; data: string };

export type Aggregate = "sum" | "average" | "median" | "highest" | "lowest" | "count";

/** What to show of a spreadsheet. Anything left out is chosen from the data. */
export interface AnalysisRequest {
  table?: string;
  measure?: string;
  aggregate: Aggregate;
  filters: Record<string, string>;
}

/** One chart: a figure per group, or over time when `grain` is set. */
export interface Series {
  name: string;
  grain: "day" | "month" | "year" | null;
  /** How many groups there are; `points` may hold only the largest. */
  groups: number;
  points: { label: string; value: number | null }[];
}

export interface ColumnProfile extends Column {
  missing: number;
  distinct: number;
  lowest: string | number | boolean | null;
  highest: string | number | boolean | null;
  average: number | null;
}

export interface Analysis {
  tables: string[];
  table: string;
  row_count: number;
  total_rows: number;
  duplicates: number;
  measures: string[];
  measure: string | null;
  aggregate: Aggregate;
  dimensions: { name: string; values: string[] }[];
  tiles: { label: string; value: number | null }[];
  trend: Series | null;
  breakdowns: Series[];
  columns: ColumnProfile[];
}

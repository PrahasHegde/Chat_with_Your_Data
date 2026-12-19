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
  | { event: "error"; data: string };

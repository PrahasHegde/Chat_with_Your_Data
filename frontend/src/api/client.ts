import { readEvents } from "./sse";
import type {
  Analysis,
  AnalysisRequest,
  AnswerEvent,
  AppInfo,
  Conversation,
  ConversationDetail,
  Document,
  Session,
  TablePreview,
} from "./types";

export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
  ) {
    super(message);
  }
}

/** Fired when the server stops accepting this browser's session. */
export const SIGNED_OUT = "signed-out";

async function request(path: string, init?: RequestInit): Promise<Response> {
  let response: Response;
  try {
    response = await fetch(`/api${path}`, init);
  } catch (error) {
    if (error instanceof DOMException && error.name === "AbortError") throw error;
    throw new ApiError("The server can't be reached. Check that it is running.", 0);
  }
  if (response.ok) return response;
  if (response.status === 401 && path !== "/session") window.dispatchEvent(new Event(SIGNED_OUT));
  const body = await response.json().catch(() => null);
  const detail = typeof body?.detail === "string" ? body.detail : null;
  throw new ApiError(detail ?? "The server could not complete the request.", response.status);
}

const json = async <T>(path: string, init?: RequestInit): Promise<T> =>
  (await request(path, init)).json();

const send = (method: string, body: unknown): RequestInit => ({
  method,
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

async function* answer(path: string, body: unknown, signal: AbortSignal) {
  const response = await request(path, { ...send("POST", body), signal });
  yield* readEvents(response.body!) as AsyncGenerator<AnswerEvent>;
}

function uploadWhole(file: File) {
  const form = new FormData();
  form.append("file", file);
  return request("/documents", { method: "POST", body: form });
}

async function uploadInParts(file: File, partBytes: number) {
  // Not crypto.randomUUID: it is missing when the app is opened over plain HTTP.
  const bytes = [...crypto.getRandomValues(new Uint8Array(16))];
  const uploadId = bytes.map((byte) => byte.toString(16).padStart(2, "0")).join("");
  const path = `/documents/parts/${uploadId}`;
  const parts = Math.ceil(file.size / partBytes);
  for (let number = 0; number < parts; number++) {
    const body = file.slice(number * partBytes, (number + 1) * partBytes);
    await request(`${path}/${number}`, { method: "PUT", body });
  }
  return request(path, send("POST", { name: file.name, parts }));
}

export const api = {
  session: () => json<Session>("/session"),
  signIn: (password: string) => json<Session>("/session", send("POST", { password })),
  signOut: () => request("/session", { method: "DELETE" }),

  info: () => json<AppInfo>("/info"),

  documents: () => json<Document[]>("/documents"),
  uploadDocument: async (file: File, partBytes: number | null = null) => {
    const response =
      partBytes && file.size > partBytes
        ? await uploadInParts(file, partBytes)
        : await uploadWhole(file);
    return { document: (await response.json()) as Document, created: response.status === 201 };
  },
  retryDocument: (id: string) => json<Document>(`/documents/${id}/retry`, { method: "POST" }),
  deleteDocument: (id: string) => request(`/documents/${id}`, { method: "DELETE" }),
  tables: (id: string) => json<TablePreview[]>(`/documents/${id}/tables`),
  analysis: (id: string, request: AnalysisRequest) =>
    json<Analysis>(`/documents/${id}/analysis`, send("POST", request)),
  insights: (id: string, request: AnalysisRequest & { model?: string }, signal: AbortSignal) =>
    answer(`/documents/${id}/insights`, request, signal),
  documentUrl: (id: string, page?: number | null) =>
    `/api/documents/${id}/file${page ? `#page=${page}&navpanes=0` : ""}`,

  conversations: (search: string) =>
    json<Conversation[]>(`/conversations?${new URLSearchParams({ q: search })}`),
  exportUrl: (id: string, format: "docx" | "md", message?: number) =>
    `/api/conversations/${id}/export?format=${format}${message ? `&message=${message}` : ""}`,
  conversation: (id: string) => json<ConversationDetail>(`/conversations/${id}`),
  createConversation: (document_ids: string[] | null) =>
    json<Conversation>("/conversations", send("POST", { document_ids })),
  updateConversation: (
    id: string,
    changes: Partial<Pick<Conversation, "title" | "document_ids">>,
  ) => json<Conversation>(`/conversations/${id}`, send("PATCH", changes)),
  deleteConversation: (id: string) => request(`/conversations/${id}`, { method: "DELETE" }),

  ask: (id: string, content: string, model: string | undefined, signal: AbortSignal) =>
    answer(`/conversations/${id}/messages`, { content, model }, signal),
  regenerate: (id: string, model: string | undefined, signal: AbortSignal) =>
    answer(`/conversations/${id}/regenerate`, { model }, signal),
};

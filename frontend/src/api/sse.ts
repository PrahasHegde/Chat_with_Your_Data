export interface ServerEvent {
  event: string;
  data: unknown;
}

/** Parse a server-sent event stream whose data payloads are JSON. */
export async function* readEvents(body: ReadableStream<Uint8Array>): AsyncGenerator<ServerEvent> {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  try {
    while (true) {
      const { done, value } = await reader.read();
      buffer += decoder.decode(value, { stream: !done });
      const blocks = buffer.split("\n\n");
      buffer = blocks.pop() ?? "";
      for (const block of blocks) {
        const fields = new Map(
          block.split("\n").map((line) => {
            const colon = line.indexOf(": ");
            return [line.slice(0, colon), line.slice(colon + 2)] as const;
          }),
        );
        const data = fields.get("data");
        if (data !== undefined) yield { event: fields.get("event") ?? "message", data: JSON.parse(data) };
      }
      if (done) return;
    }
  } finally {
    reader.releaseLock();
  }
}

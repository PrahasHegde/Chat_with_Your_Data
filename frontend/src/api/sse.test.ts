import { expect, it } from "vitest";
import { readEvents } from "./sse";

it("reassembles events split at any byte, including inside a character", async () => {
  const bytes = new TextEncoder().encode(
    'event: token\ndata: "héllo: \\n\\n✓"\n\nevent: done\ndata: {"id":1}\n\n',
  );
  for (let size = 1; size <= bytes.length; size++) {
    const body = new ReadableStream<Uint8Array>({
      start(controller) {
        for (let i = 0; i < bytes.length; i += size) controller.enqueue(bytes.slice(i, i + size));
        controller.close();
      },
    });
    const events = [];
    for await (const event of readEvents(body)) events.push(event);
    expect(events).toEqual([
      { event: "token", data: "héllo: \n\n✓" },
      { event: "done", data: { id: 1 } },
    ]);
  }
});

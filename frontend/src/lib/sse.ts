import type { ChatStreamEvent } from "./types";

// The server ends every complete answer with "[DONE]". A connection that
// closes without it was cut, and the partial text must not look finished.
export class StreamCutError extends Error {
  constructor() {
    super("The connection was cut before the answer finished. Please try again.");
    this.name = "StreamCutError";
  }
}

// SSE framing: one event = "data: <json>\n\n". A single read may hold half an
// event or several, so buffer text and split on the blank line.
// TextDecoder({ stream: true }) keeps multibyte characters split across reads.
export async function* parseEventStream(
  body: ReadableStream<Uint8Array>,
): AsyncGenerator<ChatStreamEvent> {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) throw new StreamCutError();
      buffer += decoder.decode(value, { stream: true });

      const frames = buffer.split("\n\n");
      buffer = frames.pop() ?? "";
      for (const frame of frames) {
        const payload = dataOf(frame);
        if (payload === null) continue;
        if (payload === "[DONE]") return;
        yield JSON.parse(payload) as ChatStreamEvent;
      }
    }
  } finally {
    reader.releaseLock();
  }
}

function dataOf(frame: string): string | null {
  const line = frame.split("\n").find((l) => l.startsWith("data:"));
  return line ? line.slice(5).trim() : null;
}

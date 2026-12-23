// Run with `npm test` (Node's built-in runner; no extra dependency).
import assert from "node:assert/strict";
import { test } from "node:test";
import { parseCourseIds } from "./courseIds.ts";
import { parseMarkdown, plainText } from "./markdown.ts";
import { parseEventStream, StreamCutError } from "./sse.ts";

function streamOf(...parts: Uint8Array[]): ReadableStream<Uint8Array> {
  return new ReadableStream({
    start(controller) {
      parts.forEach((part) => controller.enqueue(part));
      controller.close();
    },
  });
}

async function collect(body: ReadableStream<Uint8Array>) {
  const events = [];
  for await (const event of parseEventStream(body)) events.push(event);
  return events;
}

const encode = (text: string) => new TextEncoder().encode(text);

test("events survive any split, including inside a multibyte character", async () => {
  const bytes = encode('data: {"type":"content","delta":"课程"}\n\ndata: [DONE]\n\n');
  for (let cut = 1; cut < bytes.length; cut++) {
    const events = await collect(streamOf(bytes.slice(0, cut), bytes.slice(cut)));
    assert.deepEqual(events, [{ type: "content", delta: "课程" }]);
  }
});

test("a stream without [DONE] is an error, not a complete answer", async () => {
  await assert.rejects(
    collect(streamOf(encode('data: {"type":"content","delta":"half"}\n\n'))),
    StreamCutError,
  );
});

test("course ids are read from free-form input", () => {
  assert.deepEqual(parseCourseIds("ece220, CS 225 math-241; ECE 220"), [
    "ECE 220",
    "CS 225",
    "MATH 241",
  ]);
  assert.deepEqual(parseCourseIds("nothing here 42"), []);
});

test("markdown subset: bold, lists, headings", () => {
  assert.deepEqual(parseMarkdown("**ECE 391**: hi\n- a\n- **b**\n\nend"), [
    { kind: "paragraph", spans: [{ text: "ECE 391", bold: true }, { text: ": hi", bold: false }] },
    { kind: "list", items: [[{ text: "a", bold: false }], [{ text: "b", bold: true }]] },
    { kind: "paragraph", spans: [{ text: "end", bold: false }] },
  ]);
});

test("unfinished bold while streaming stays literal text", () => {
  assert.deepEqual(parseMarkdown("**ECE"), [
    { kind: "paragraph", spans: [{ text: "**ECE", bold: false }] },
  ]);
});

test("HTML is kept as text", () => {
  const [block] = parseMarkdown("<img src=x onerror=alert(1)>");
  assert.deepEqual(block, {
    kind: "paragraph",
    spans: [{ text: "<img src=x onerror=alert(1)>", bold: false }],
  });
});

test("screen readers get the answer without markup", () => {
  assert.equal(plainText("**CS 225** is:\n- **big**\n- fun"), "CS 225 is:\nbig\nfun");
});

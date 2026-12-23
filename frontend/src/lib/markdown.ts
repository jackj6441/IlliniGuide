// The small Markdown subset our answers use: paragraphs, "- " lists, **bold**.
// Output is plain data rendered as React nodes, so model text can never
// inject HTML.
export type Span = { text: string; bold: boolean };
export type Block =
  | { kind: "paragraph"; spans: Span[] }
  | { kind: "list"; items: Span[][] };

export function parseMarkdown(text: string): Block[] {
  const blocks: Block[] = [];
  for (const line of text.split("\n")) {
    const trimmed = line.trim();
    if (!trimmed) continue;
    const item = /^(?:[-*•]|\d+\.)\s+(.*)$/.exec(trimmed);
    if (!item) {
      const heading = /^#{1,6}\s+(.*)$/.exec(trimmed);
      const content = heading ? `**${heading[1]}**` : trimmed;
      blocks.push({ kind: "paragraph", spans: parseSpans(content) });
      continue;
    }
    const last = blocks[blocks.length - 1];
    if (last?.kind === "list") last.items.push(parseSpans(item[1]));
    else blocks.push({ kind: "list", items: [parseSpans(item[1])] });
  }
  return blocks;
}

function parseSpans(text: string): Span[] {
  return text
    .split(/(\*\*[^*]+\*\*)/)
    .filter(Boolean)
    .map((part) =>
      part.startsWith("**") && part.endsWith("**") && part.length > 4
        ? { text: part.slice(2, -2), bold: true }
        : { text: part, bold: false },
    );
}

/** The same text without markup, for screen readers. */
export function plainText(text: string): string {
  const join = (spans: Span[]) => spans.map((span) => span.text).join("");
  return parseMarkdown(text)
    .flatMap((block) => (block.kind === "list" ? block.items.map(join) : [join(block.spans)]))
    .join("\n");
}

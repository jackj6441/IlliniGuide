import { parseMarkdown, type Span } from "../lib/markdown";
import styles from "./Markdown.module.css";

export default function Markdown({ text }: { text: string }) {
  return (
    <div className={styles.root}>
      {parseMarkdown(text).map((block, i) =>
        block.kind === "list" ? (
          <ul key={i}>
            {block.items.map((spans, j) => (
              <li key={j}>
                <Spans spans={spans} />
              </li>
            ))}
          </ul>
        ) : (
          <p key={i}>
            <Spans spans={block.spans} />
          </p>
        ),
      )}
    </div>
  );
}

function Spans({ spans }: { spans: Span[] }) {
  return spans.map((s, i) => (s.bold ? <strong key={i}>{s.text}</strong> : s.text));
}

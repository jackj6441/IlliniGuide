import type { AnswerMode, ChatMessage, ChatMessageMeta } from "../lib/types";
import CitationList from "./CitationList";
import Markdown from "./Markdown";
import styles from "./MessageBubble.module.css";

type Props = {
  message: ChatMessage;
  onShowTrace?: (meta: ChatMessageMeta) => void;
  onRetry?: () => void;
};

const MODE_NOTICE: Partial<Record<AnswerMode, string>> = {
  evidence_only: "Written directly from course data, without a language model.",
  llm_truncated: "This answer was cut off before it finished.",
};

export default function MessageBubble({ message, onShowTrace, onRetry }: Props) {
  if (message.role === "user") {
    return (
      <div className={`${styles.row} ${styles.rowUser}`}>
        <div className={`${styles.bubble} ${styles.bubbleUser}`}>{message.content}</div>
      </div>
    );
  }

  const { meta } = message;
  const notice = message.stopped
    ? "You stopped this answer."
    : meta && MODE_NOTICE[meta.answer_mode];
  return (
    <div className={styles.row}>
      <div className={`${styles.bubble} ${styles.bubbleAssistant}`}>
        {message.streaming && !message.content ? (
          <p className={styles.pending}>Looking up course data…</p>
        ) : (
          <Markdown text={message.content} />
        )}
        {message.error && (
          <div className={styles.error} role="alert">
            <span>{message.error}</span>
            {onRetry && (
              <button type="button" className={styles.action} onClick={onRetry}>
                Try again
              </button>
            )}
          </div>
        )}
        {!message.streaming && notice && <p className={styles.notice}>{notice}</p>}
        {meta && meta.citations.length > 0 && (
          <details className={styles.sources}>
            <summary>Sources ({meta.citations.length})</summary>
            <CitationList citations={meta.citations} />
          </details>
        )}
        {meta?.debug_trace && onShowTrace && (
          <div className={styles.debug}>
            {meta.debug_trace.intent}, {meta.latency_ms} ms
            <button type="button" className={styles.action} onClick={() => onShowTrace(meta)}>
              View trace
            </button>
          </div>
        )}
      </div>
    </div>
  );
}

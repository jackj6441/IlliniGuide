import { useEffect, useRef } from "react";
import { plainText } from "../lib/markdown";
import type { ChatMessage, ChatMessageMeta } from "../lib/types";
import MessageBubble from "./MessageBubble";
import styles from "./MessageList.module.css";

type Props = {
  messages: ChatMessage[];
  onShowTrace: (meta: ChatMessageMeta) => void;
  onRetry: () => void;
};

export default function MessageList({ messages, onShowTrace, onRetry }: Props) {
  const bottomRef = useRef<HTMLDivElement>(null);
  const last = messages[messages.length - 1];

  // Follow new text; "nearest" does nothing when the end is already visible.
  useEffect(() => {
    bottomRef.current?.scrollIntoView({ block: "nearest" });
  }, [messages]);

  return (
    <div className={styles.list}>
      {messages.map((m) => (
        <MessageBubble
          key={m.id}
          message={m}
          onShowTrace={onShowTrace}
          onRetry={m === last ? onRetry : undefined}
        />
      ))}
      <div ref={bottomRef} />
      {/* Announce the finished answer once instead of every token. */}
      <div className={styles.srOnly} aria-live="polite">
        {last?.role === "assistant" && !last.streaming ? plainText(last.content) : ""}
      </div>
    </div>
  );
}

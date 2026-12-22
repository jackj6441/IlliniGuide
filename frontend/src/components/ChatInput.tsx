import { useEffect, useRef, useState } from "react";
import styles from "./ChatInput.module.css";

type Props = {
  onSend: (message: string) => void;
  onStop: () => void;
  streaming: boolean;
};

export default function ChatInput({ onSend, onStop, streaming }: Props) {
  const [value, setValue] = useState("");
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  // Grow the textarea with content up to ~6 lines, then scroll internally.
  useEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 160)}px`;
  }, [value]);

  const submit = () => {
    const trimmed = value.trim();
    if (!trimmed || streaming) return;
    onSend(trimmed);
    setValue("");
  };

  return (
    <form
      className={styles.form}
      onSubmit={(e) => {
        e.preventDefault();
        submit();
      }}
    >
      <textarea
        ref={textareaRef}
        className={styles.textarea}
        placeholder="Can I take ECE 391 after ECE 220?"
        aria-label="Your question"
        maxLength={2000}
        value={value}
        onChange={(e) => setValue(e.target.value)}
        onKeyDown={(e) => {
          // isComposing: Enter also confirms Chinese/Japanese input methods.
          if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
            e.preventDefault();
            submit();
          }
        }}
        rows={1}
      />
      {streaming ? (
        <button
          type="button"
          className={`${styles.button} ${styles.buttonStop}`}
          onClick={onStop}
        >
          Stop
        </button>
      ) : (
        <button
          type="submit"
          className={styles.button}
          disabled={!value.trim()}
        >
          Send
        </button>
      )}
    </form>
  );
}

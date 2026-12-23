import { useEffect, useReducer, useRef, useState } from "react";
import ChatInput from "../components/ChatInput";
import MessageList from "../components/MessageList";
import SuggestedPrompts from "../components/SuggestedPrompts";
import TraceDrawer from "../components/TraceDrawer";
import { streamChat } from "../lib/api";
import { useApp } from "../lib/AppContext";
import type { ChatMessage, ChatMessageMeta } from "../lib/types";
import styles from "./ChatPage.module.css";

type State = {
  messages: ChatMessage[];
  streaming: boolean;
};

type Action =
  | { type: "user_send"; id: string; content: string }
  | { type: "assistant_open"; id: string }
  | { type: "assistant_chunk"; delta: string }
  | { type: "assistant_meta"; meta: ChatMessageMeta }
  | { type: "assistant_close"; stopped: boolean }
  | { type: "reset" }
  | { type: "assistant_error"; error: string };

function reducer(state: State, action: Action): State {
  switch (action.type) {
    case "user_send":
      return {
        ...state,
        streaming: true,
        messages: [
          ...state.messages,
          { id: action.id, role: "user", content: action.content },
        ],
      };
    case "assistant_open":
      return {
        ...state,
        messages: [
          ...state.messages,
          { id: action.id, role: "assistant", content: "", streaming: true },
        ],
      };
    case "assistant_chunk":
      return {
        ...state,
        messages: patchLast(state.messages, (m) => ({
          ...m,
          content: m.content + action.delta,
        })),
      };
    case "assistant_meta":
      return {
        ...state,
        messages: patchLast(state.messages, (m) => ({ ...m, meta: action.meta })),
      };
    case "assistant_close":
      return {
        ...state,
        streaming: false,
        messages: patchLast(state.messages, (m) => ({
          ...m,
          streaming: false,
          stopped: action.stopped,
        })),
      };
    case "assistant_error":
      return {
        ...state,
        streaming: false,
        messages: patchLast(state.messages, (m) => ({
          ...m,
          streaming: false,
          error: action.error,
        })),
      };
    case "reset":
      return INITIAL;
  }
}

function patchLast(
  messages: ChatMessage[],
  fn: (m: ChatMessage) => ChatMessage,
): ChatMessage[] {
  if (messages.length === 0) return messages;
  const last = messages[messages.length - 1];
  if (last.role !== "assistant") return messages;
  return [...messages.slice(0, -1), fn(last)];
}

const INITIAL: State = { messages: [], streaming: false };

let messageIdSeq = 0;
const nextId = () => `m${++messageIdSeq}`;

// Keeps the conversation while the user visits Compare or Recommend.
let savedState = INITIAL;

export default function ChatPage() {
  const { completedCourses, debug } = useApp();
  const [state, dispatch] = useReducer(reducer, savedState);
  const abortRef = useRef<AbortController | null>(null);
  const [traceMeta, setTraceMeta] = useState<ChatMessageMeta | null>(null);

  useEffect(() => {
    savedState = {
      streaming: false,
      messages: state.messages.map((m) =>
        m.streaming ? { ...m, streaming: false, stopped: true } : m,
      ),
    };
  }, [state]);

  useEffect(() => () => abortRef.current?.abort(), []);

  const send = async (message: string) => {
    const history = state.messages.filter((m) => m.role === "user").map((m) => m.content);
    const answers = state.messages.flatMap((m, i) => {
      const next = state.messages[i + 1];
      return m.role === "user" ? [next?.role === "assistant" ? next.content : ""] : [];
    });
    // Lets "the second one" and "anything else?" refer to the last answer.
    const context = state.messages.filter((m) => m.meta).pop()?.meta?.context ?? null;
    dispatch({ type: "user_send", id: nextId(), content: message });
    dispatch({ type: "assistant_open", id: nextId() });

    const controller = new AbortController();
    abortRef.current = controller;
    try {
      const events = streamChat(message, {
        completedCourses,
        history,
        answers,
        context,
        debug,
        signal: controller.signal,
      });
      for await (const event of events) {
        if (event.type === "content") {
          dispatch({ type: "assistant_chunk", delta: event.delta });
        } else {
          const { type: _type, ...meta } = event;
          dispatch({ type: "assistant_meta", meta });
        }
      }
      dispatch({ type: "assistant_close", stopped: false });
    } catch (err) {
      if (controller.signal.aborted) {
        dispatch({ type: "assistant_close", stopped: true });
      } else {
        const error = err instanceof Error ? err.message : String(err);
        dispatch({ type: "assistant_error", error });
      }
    }
  };

  const retry = () => {
    const question = state.messages.filter((m) => m.role === "user").pop();
    if (question) void send(question.content);
  };

  return (
    <div className={styles.page}>
      <header className={styles.header}>
        <h1 className={styles.title}>Ask about ECE and CS courses</h1>
        {state.messages.length > 0 && !state.streaming && (
          <button
            type="button"
            className={styles.reset}
            onClick={() => dispatch({ type: "reset" })}
          >
            New chat
          </button>
        )}
      </header>

      <div className={styles.thread}>
        {state.messages.length === 0 ? (
          <div className={styles.empty}>
            <p className={styles.emptyLead}>
              Check prerequisites, look up GPA data, compare courses, or find
              courses for a direction. Answers come from the UIUC catalog and
              public grade data, with sources.
            </p>
            <SuggestedPrompts onPick={send} />
          </div>
        ) : (
          <MessageList messages={state.messages} onShowTrace={setTraceMeta} onRetry={retry} />
        )}
      </div>

      <div className={styles.inputWrap}>
        <ChatInput
          onSend={send}
          onStop={() => abortRef.current?.abort()}
          streaming={state.streaming}
        />
      </div>

      {traceMeta && <TraceDrawer meta={traceMeta} onClose={() => setTraceMeta(null)} />}
    </div>
  );
}

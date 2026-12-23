import { parseEventStream } from "./sse";
import type {
  ChatStreamEvent,
  CompareResponse,
  ConversationContext,
  Meta,
  RecommendResponse,
} from "./types";

const MAX_HISTORY = 6; // backend limit, see MAX_HISTORY_TURNS
const MAX_ANSWER_CHARS = 4000; // backend limit of the same name

async function request(path: string, body?: unknown, signal?: AbortSignal) {
  let response: Response;
  try {
    response = await fetch(path, {
      method: body === undefined ? "GET" : "POST",
      headers: body === undefined ? {} : { "Content-Type": "application/json" },
      body: body === undefined ? undefined : JSON.stringify(body),
      signal,
    });
  } catch (err) {
    if (signal?.aborted) throw err;
    throw new Error("Can't reach IlliniGuide. Check your connection and try again.");
  }
  if (!response.ok) throw new Error(await readableError(response));
  return response;
}

async function readableError(response: Response): Promise<string> {
  if (response.status === 429) return "Too many requests. Wait a few seconds and try again.";
  const body = await response.json().catch(() => null);
  if (response.status === 422 && Array.isArray(body?.detail)) {
    // Pydantic prefixes messages raised by validators.
    return String(body.detail[0]?.msg ?? "Invalid input").replace(/^Value error, /, "");
  }
  if (response.status === 503) {
    return "IlliniGuide is busy or restarting. Please try again in a few seconds.";
  }
  return "Something went wrong on our side. Please try again.";
}

export async function fetchMeta(): Promise<Meta> {
  return (await request("/api/meta")).json();
}

export async function compareCourses(
  courseIds: string[],
  dimension: string | null,
  completedCourses: string[],
): Promise<CompareResponse> {
  const response = await request("/api/compare", {
    course_ids: courseIds,
    dimension,
    completed_courses: completedCourses,
  });
  return response.json();
}

export async function recommendCourses(
  targetDirection: string,
  completedCourses: string[],
  debug: boolean,
): Promise<RecommendResponse> {
  const response = await request("/api/recommend", {
    target_direction: targetDirection,
    completed_courses: completedCourses,
    debug,
  });
  return response.json();
}

export async function* streamChat(
  message: string,
  options: {
    completedCourses: string[];
    history: string[];
    // The answer to each question in `history`; "" when it failed.
    answers: string[];
    context: ConversationContext | null;
    debug: boolean;
    signal: AbortSignal;
  },
): AsyncGenerator<ChatStreamEvent> {
  const response = await request(
    "/api/chat/stream",
    {
      message,
      completed_courses: options.completedCourses,
      history: options.history.slice(-MAX_HISTORY),
      answers: options.answers.slice(-MAX_HISTORY).map((text) => text.slice(0, MAX_ANSWER_CHARS)),
      context: options.context,
      debug: options.debug,
    },
    options.signal,
  );
  if (!response.body) throw new Error("This browser does not support streaming.");
  yield* parseEventStream(response.body);
}

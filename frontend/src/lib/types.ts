// Mirrors backend/app/schemas.py — kept minimal to avoid drift.

export type Citation = {
  source_name: string;
  source_url: string;
  course_id: string | null;
  snippet: string;
};

export type ToolCall = {
  tool_name: string;
  arguments: Record<string, unknown>;
  status: "success" | "error" | "skipped";
  latency_ms: number;
  result_summary?: Record<string, unknown> | null;
  error?: string | null;
};

export type DebugTrace = {
  intent: string;
  tool_calls: ToolCall[];
  retrieved_chunks: Array<Record<string, unknown>>;
  recommendation_scores: Array<Record<string, unknown>>;
  notes: string[];
};

// How the text was produced. The UI must never present a cut-off or
// template answer as a complete model answer.
export type AnswerMode = "llm" | "evidence_only" | "llm_truncated";

export type ChatMessageMeta = {
  answer_mode: AnswerMode;
  citations: Citation[];
  used_tools: string[];
  latency_ms: number;
  context?: ConversationContext;
  debug_trace?: DebugTrace;
};

// Opaque to the UI: returned by the server and sent back unchanged.
export type ConversationContext = Record<string, unknown>;

export type ChatMessage = {
  id: string;
  role: "user" | "assistant";
  content: string;
  meta?: ChatMessageMeta;
  streaming?: boolean;
  stopped?: boolean;
  error?: string;
};

// Server-Sent Events emitted by POST /api/chat/stream.
export type ChatStreamEvent =
  | { type: "content"; delta: string }
  | ({ type: "metadata" } & ChatMessageMeta);

// GET /api/meta
export type Direction = { key: string; label: string };

export type Meta = {
  catalog_term: string | null;
  course_count: number;
  directions: Direction[];
  debug_available: boolean;
};

// POST /api/compare
export type ComparisonCourseItem = {
  course_id: string;
  title: string | null;
  career_tags: string[];
  direction_match: "match" | "no_match" | "not_requested";
  average_gpa: number | null;
  prerequisite_readiness: string;
  missing_prerequisites: string[];
  requirements: string[];
  notes: string[];
  description: string | null;
  credit_hours: string | null;
  source_url: string | null;
};

export type CompareResponse = {
  summary: string;
  comparison: {
    course_ids: string[];
    dimension: string | null;
    courses: ComparisonCourseItem[];
  };
};

// POST /api/recommend
export type Recommendation = {
  course_id: string;
  title: string;
  reason: string;
  description: string | null;
  average_gpa: number | null;
  citations: Citation[];
};

export type RecommendDebugScore = {
  course_id: string;
  score: number;
  score_breakdown: Record<string, number>;
};

export type RecommendResponse = {
  recommendations: Recommendation[];
  debug_scores: RecommendDebugScore[] | null;
};

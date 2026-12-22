import { useEffect, useRef, useState } from "react";
import CitationList from "../components/CitationList";
import { recommendCourses } from "../lib/api";
import { useApp } from "../lib/AppContext";
import type {
  RecommendDebugScore,
  RecommendResponse,
  Recommendation,
} from "../lib/types";
import styles from "./RecommendPage.module.css";

type Status =
  | { kind: "idle" }
  | { kind: "loading" }
  | { kind: "ok"; data: RecommendResponse }
  | { kind: "error"; message: string };

export default function RecommendPage() {
  const { meta, metaError, completedCourses, debug } = useApp();
  const [direction, setDirection] = useState<string | null>(null);
  const [status, setStatus] = useState<Status>({ kind: "idle" });
  const latestRequest = useRef(0);

  const choose = async (key: string) => {
    const requestId = ++latestRequest.current;
    setDirection(key);
    setStatus({ kind: "loading" });
    let next: Status;
    try {
      next = { kind: "ok", data: await recommendCourses(key, completedCourses, debug) };
    } catch (err) {
      next = { kind: "error", message: err instanceof Error ? err.message : String(err) };
    }
    // A slow earlier reply must not replace the current direction's result.
    if (requestId === latestRequest.current) setStatus(next);
  };

  // Keep the visible list in step with the completed courses.
  useEffect(() => {
    if (direction) void choose(direction);
  }, [completedCourses]);

  return (
    <div className={styles.page}>
      <header className={styles.header}>
        <h1 className={styles.title}>Find courses for a direction</h1>
        <p className={styles.lead}>
          Ranked by fit, prerequisites, course level and average GPA. Courses
          you've completed are left out.
        </p>
      </header>

      <div className={styles.chips} role="group" aria-label="Direction">
        {meta?.directions.map((d) => (
          <button
            key={d.key}
            type="button"
            className={direction === d.key ? `${styles.chip} ${styles.chipActive}` : styles.chip}
            aria-pressed={direction === d.key}
            onClick={() => void choose(d.key)}
          >
            {d.label}
          </button>
        ))}
      </div>

      {metaError && <div className={styles.error} role="alert">{metaError}</div>}
      {status.kind === "error" && (
        <div className={styles.error} role="alert">
          {status.message}
        </div>
      )}
      {status.kind === "loading" && <p className={styles.lead}>Finding courses…</p>}
      {status.kind === "ok" && <Result data={status.data} />}
    </div>
  );
}

function Result({ data }: { data: RecommendResponse }) {
  const debugMap = new Map<string, RecommendDebugScore>();
  for (const score of data.debug_scores ?? []) {
    debugMap.set(score.course_id, score);
  }

  if (data.recommendations.length === 0) {
    return (
      <p className={styles.lead}>
        You've already completed every course we have for this direction.
      </p>
    );
  }

  return (
    <section aria-live="polite">
      <div className={styles.list}>
        {data.recommendations.map((rec) => (
          <RecommendationCard
            key={rec.course_id}
            rec={rec}
            debug={debugMap.get(rec.course_id)}
          />
        ))}
      </div>
    </section>
  );
}

function RecommendationCard({
  rec,
  debug,
}: {
  rec: Recommendation;
  debug?: RecommendDebugScore;
}) {
  return (
    <div className={styles.card}>
      <div className={styles.cardHeader}>
        <div className={styles.cardTitle}>
          <h2 className={styles.courseId}>{rec.course_id}</h2>
          <span className={styles.courseTitle}>{rec.title}</span>
        </div>
        {debug && (
          <span className={styles.score} title="composite score">
            {debug.score.toFixed(2)}
          </span>
        )}
      </div>

      {rec.description && <p className={styles.description}>{rec.description}</p>}
      <p className={styles.reason}>
        {rec.reason}
        {rec.average_gpa !== null && ` Average GPA ${rec.average_gpa.toFixed(2)}.`}
      </p>
      <CitationList citations={rec.citations.slice(0, 1)} compact />

      {debug && <ScoreBreakdown breakdown={debug.score_breakdown} />}
    </div>
  );
}

function ScoreBreakdown({
  breakdown,
}: {
  breakdown: Record<string, number>;
}) {
  const entries = Object.entries(breakdown);
  return (
    <div className={styles.breakdown}>
      <div className={styles.breakdownLabel}>score breakdown</div>
      <div className={styles.bars}>
        {entries.map(([key, value]) => (
          <div key={key} className={styles.bar}>
            <span className={styles.barLabel}>
              {key.replace(/_/g, " ")}
            </span>
            <div className={styles.barTrack}>
              <div
                className={styles.barFill}
                style={{ width: `${Math.max(0, Math.min(1, value)) * 100}%` }}
              />
            </div>
            <span className={styles.barValue}>{value.toFixed(2)}</span>
          </div>
        ))}
      </div>
    </div>
  );
}

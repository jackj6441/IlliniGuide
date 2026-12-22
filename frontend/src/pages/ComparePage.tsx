import { useState } from "react";
import { compareCourses } from "../lib/api";
import { useApp } from "../lib/AppContext";
import type { CompareResponse, ComparisonCourseItem } from "../lib/types";
import styles from "./ComparePage.module.css";

type Status =
  | { kind: "idle" }
  | { kind: "loading" }
  | { kind: "ok"; data: CompareResponse }
  | { kind: "error"; message: string };

export default function ComparePage() {
  const { meta, completedCourses } = useApp();
  const [courseA, setCourseA] = useState("ECE 408");
  const [courseB, setCourseB] = useState("CS 433");
  const [dimension, setDimension] = useState("ai_infra");
  const [status, setStatus] = useState<Status>({ kind: "idle" });

  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    const ids = [courseA.trim(), courseB.trim()].filter(Boolean);
    if (ids.length < 2) {
      setStatus({ kind: "error", message: "Enter two course ids, for example ECE 408 and CS 433." });
      return;
    }
    setStatus({ kind: "loading" });
    try {
      const data = await compareCourses(ids, dimension || null, completedCourses);
      setStatus({ kind: "ok", data });
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      setStatus({ kind: "error", message: msg });
    }
  };

  return (
    <div className={styles.page}>
      <header className={styles.header}>
        <h1 className={styles.title}>Compare two courses</h1>
        <p className={styles.lead}>
          Content, average GPA and prerequisites side by side. Add the courses
          you've completed to see what you still need.
        </p>
      </header>

      <form className={styles.form} onSubmit={submit}>
        <label className={styles.field}>
          <span className={styles.fieldLabel}>First course</span>
          <input
            className={styles.input}
            value={courseA}
            onChange={(e) => setCourseA(e.target.value)}
            placeholder="ECE 408"
            disabled={status.kind === "loading"}
          />
        </label>
        <label className={styles.field}>
          <span className={styles.fieldLabel}>Second course</span>
          <input
            className={styles.input}
            value={courseB}
            onChange={(e) => setCourseB(e.target.value)}
            placeholder="CS 433"
            disabled={status.kind === "loading"}
          />
        </label>
        <label className={styles.field}>
          <span className={styles.fieldLabel}>Direction</span>
          <select
            className={styles.select}
            value={dimension}
            onChange={(e) => setDimension(e.target.value)}
            disabled={status.kind === "loading"}
          >
            <option value="">Any</option>
            {meta?.directions.map((d) => (
              <option key={d.key} value={d.key}>
                {d.label}
              </option>
            ))}
          </select>
        </label>
        <button
          type="submit"
          className={styles.submit}
          disabled={status.kind === "loading"}
        >
          {status.kind === "loading" ? "Comparing…" : "Compare"}
        </button>
      </form>

      {status.kind === "error" && (
        <div className={styles.error} role="alert">{status.message}</div>
      )}

      {status.kind === "ok" && <Result data={status.data} />}
    </div>
  );
}

function Result({ data }: { data: CompareResponse }) {
  const { meta } = useApp();
  const { courses, dimension } = data.comparison;
  const direction = meta?.directions.find((d) => d.key === dimension)?.label;

  return (
    <section className={styles.result} aria-live="polite">
      <p className={styles.summary}>{data.summary}</p>
      <div className={styles.grid}>
        {courses.map((item) => (
          <CourseCard key={item.course_id} item={item} direction={direction} />
        ))}
      </div>
    </section>
  );
}

const READINESS: Record<string, string> = {
  likely_ready: "You meet the listed prerequisites",
  missing_prerequisites: "You still need some",
  unknown: "Ask an advisor",
};

function CourseCard({ item, direction }: { item: ComparisonCourseItem; direction?: string }) {
  const readiness = READINESS[item.prerequisite_readiness];
  return (
    <article className={styles.card}>
      <div className={styles.cardHeader}>
        <h2 className={styles.courseId}>{item.course_id}</h2>
        {item.title && <span className={styles.courseTitle}>{item.title}</span>}
      </div>
      {item.description && <p className={styles.description}>{item.description}</p>}
      <dl className={styles.facts}>
        {direction && (
          <Fact label={`Fits ${direction}`}>
            {item.direction_match === "match" ? "Yes" : "Not tagged for it"}
          </Fact>
        )}
        <Fact label="Average GPA">
          {item.average_gpa !== null ? item.average_gpa.toFixed(2) : "No published data"}
        </Fact>
        {item.credit_hours && <Fact label="Credit">{item.credit_hours}</Fact>}
        <Fact label="Prerequisites">
          {item.requirements.length > 0 ? item.requirements.join("; ") : "No specific courses listed"}
        </Fact>
        {readiness && <Fact label="Your status">{readiness}</Fact>}
        {item.missing_prerequisites.length > 0 && (
          <Fact label="Still needed">{item.missing_prerequisites.join("; ")}</Fact>
        )}
      </dl>
      {item.source_url && (
        <a className={styles.link} href={item.source_url} target="_blank" rel="noreferrer noopener">
          {item.course_id} in Course Explorer
        </a>
      )}
    </article>
  );
}

function Fact({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <div className={styles.row}>
      <dt className={styles.rowLabel}>{label}</dt>
      <dd className={styles.rowValue}>{children}</dd>
    </div>
  );
}

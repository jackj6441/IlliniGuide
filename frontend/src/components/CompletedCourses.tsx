import { useState } from "react";
import { useApp } from "../lib/AppContext";
import { parseCourseIds } from "../lib/courseIds";
import styles from "./CompletedCourses.module.css";

const MAX_COURSES = 60; // backend limit, see MAX_COMPLETED_COURSES

export default function CompletedCourses() {
  const { completedCourses, setCompletedCourses } = useApp();
  const [text, setText] = useState("");
  const [error, setError] = useState<string | null>(null);

  const add = (e: React.FormEvent) => {
    e.preventDefault();
    const ids = parseCourseIds(text);
    if (ids.length === 0) {
      setError("Enter a course id such as ECE 220.");
      return;
    }
    const merged = [...new Set([...completedCourses, ...ids])];
    if (merged.length > MAX_COURSES) {
      setError(`You can list up to ${MAX_COURSES} courses.`);
      return;
    }
    setCompletedCourses(merged);
    setText("");
    setError(null);
  };

  return (
    <section className={styles.root} aria-labelledby="completed-heading">
      <h2 id="completed-heading" className={styles.heading}>
        Courses you've completed
      </h2>
      <form className={styles.form} onSubmit={add}>
        <input
          className={styles.input}
          value={text}
          onChange={(e) => setText(e.target.value)}
          placeholder="ECE 220, CS 225"
          aria-label="Add completed courses"
          aria-describedby="completed-hint"
          aria-invalid={error !== null}
        />
        <button type="submit" className={styles.add}>
          Add
        </button>
      </form>
      <p id="completed-hint" className={error ? styles.error : styles.hint} role={error ? "alert" : undefined}>
        {error ?? "Used for prerequisite checks. Saved only in this browser."}
      </p>
      {completedCourses.length > 0 && (
        <ul className={styles.chips}>
          {completedCourses.map((id) => (
            <li key={id}>
              <button
                type="button"
                className={styles.chip}
                onClick={() => setCompletedCourses(completedCourses.filter((c) => c !== id))}
                aria-label={`Remove ${id}`}
              >
                {id} <span aria-hidden>×</span>
              </button>
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}

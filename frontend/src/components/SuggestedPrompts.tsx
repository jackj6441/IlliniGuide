import styles from "./SuggestedPrompts.module.css";

const PROMPTS = [
  "Which is harder, ECE 391 or CS 341?",
  "I've taken ECE 220. Can I take ECE 391?",
  "Compare ECE 408 and CS 433 for AI infrastructure",
  "I've done CS 225 and CS 233. Plan my next 2 semesters for AI infrastructure",
  "400-level CS classes with a GPA above 3.6 and no heavy math",
  "How has the GPA of CS 374 changed over time?",
];

type Props = { onPick: (text: string) => void };

export default function SuggestedPrompts({ onPick }: Props) {
  return (
    <div className={styles.grid}>
      {PROMPTS.map((prompt) => (
        <button key={prompt} type="button" className={styles.chip} onClick={() => onPick(prompt)}>
          {prompt}
        </button>
      ))}
    </div>
  );
}

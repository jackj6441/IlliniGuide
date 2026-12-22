import styles from "./SuggestedPrompts.module.css";

const PROMPTS = [
  "Which is harder, ECE 391 or CS 341?",
  "I've taken ECE 220. Can I take ECE 391?",
  "Compare ECE 408 and CS 433 for AI infrastructure",
  "What are the easiest 400-level CS classes?",
  "Which courses are good for security?",
  "What does CS 225 unlock?",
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

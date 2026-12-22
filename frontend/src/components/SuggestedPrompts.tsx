import styles from "./SuggestedPrompts.module.css";

const PROMPTS = [
  "What is ECE 391 about?",
  "I've taken ECE 220. Can I take ECE 391?",
  "Compare ECE 408 and CS 433 for AI infrastructure",
  "Which courses are good for security?",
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

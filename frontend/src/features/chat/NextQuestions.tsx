import { CornerDownRight } from "lucide-react";

interface Props {
  questions: string[];
  onAsk: (question: string) => void;
}

/** Follow-up questions suggested with the latest answer. */
export function NextQuestions({ questions, onAsk }: Props) {
  if (questions.length === 0) return null;
  return (
    <ul aria-label="Suggested questions" className="divide-y divide-line border-y border-line">
      {questions.map((question) => (
        <li key={question}>
          <button
            type="button"
            onClick={() => onAsk(question)}
            className="flex w-full items-start gap-2.5 px-1 py-2.5 text-left text-[0.95rem] text-muted hover:text-ink"
          >
            <CornerDownRight size={16} className="mt-1 shrink-0" aria-hidden />
            {question}
          </button>
        </li>
      ))}
    </ul>
  );
}

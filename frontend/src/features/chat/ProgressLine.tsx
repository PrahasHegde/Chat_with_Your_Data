import { LoaderCircle } from "lucide-react";
import type { LiveAnswer } from "./AnswerProvider";

function describe({ status, sources, progress }: LiveAnswer) {
  if (status === "writing") {
    if (sources.length === 0) return "Thinking…";
    return progress?.searches.length ? "Reading what was found for" : "Writing the answer…";
  }
  if (!progress) return "Working out what to look for…";
  if (progress.stage === "calculating") return "Calculating from your spreadsheets…";
  return progress.searches.length > 0 ? "Searching your documents for" : "Reading your documents…";
}

/** Says what is happening until the first words of an answer arrive. */
export function ProgressLine({ answer }: { answer: LiveAnswer }) {
  const searches = answer.progress?.searches ?? [];
  return (
    <div role="status" className="flex gap-2.5 text-muted">
      <LoaderCircle size={17} className="mt-1 shrink-0 animate-spin" aria-hidden />
      <div>
        {describe(answer)}
        {searches.length > 0 && (
          <ul className="mt-1 text-sm">
            {searches.map((search) => (
              <li key={search}>{search}</li>
            ))}
          </ul>
        )}
      </div>
    </div>
  );
}

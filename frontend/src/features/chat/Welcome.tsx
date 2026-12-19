import { Upload } from "lucide-react";
import { useDocuments, useInfo } from "@/api/queries";
import type { Document } from "@/api/types";
import { isSpreadsheet } from "@/features/data/format";
import { UploadButton } from "@/features/library/UploadButton";

/** Questions about the newest documents, by name so that the right ones are searched. */
function starters(documents: Document[]): string[] {
  const name = (d: Document) => d.name.slice(0, d.name.length - d.extension.length);
  const newest = [...documents].sort((a, b) => b.created_at.localeCompare(a.created_at));
  const [text, second] = newest.filter((d) => !isSpreadsheet(d.extension));
  const sheet = newest.find((d) => isSpreadsheet(d.extension));
  return [
    text && `Summarise ${name(text)}`,
    text && `Which rules, dates and amounts in ${name(text)} should I know about?`,
    sheet && `What stands out in ${name(sheet)}?`,
    second && `Summarise ${name(second)}`,
  ].filter((question) => question !== undefined);
}

export function Welcome({ onAsk }: { onAsk: (question: string) => void }) {
  const { data: documents, isSuccess } = useDocuments();
  const { data: info } = useInfo();
  if (!isSuccess) return null;

  if (documents.length === 0) {
    return (
      <div className="m-auto w-full max-w-xl py-10">
        <h1 className="text-3xl font-semibold tracking-tight text-balance">
          Ask your documents anything
        </h1>
        <p className="mt-3 text-muted">
          Every answer points to the passage it came from, so you can check it yourself.
        </p>
        <UploadButton className="mt-8 flex w-full flex-col items-center gap-1 rounded-2xl border-2 border-dashed border-line bg-surface px-6 py-12 hover:border-primary">
          <Upload className="mb-2 text-primary" aria-hidden />
          <span className="font-medium">Choose files or drop them here</span>
          {info && (
            <span className="text-sm text-muted">
              {info.extensions.map((e) => e.slice(1).toUpperCase()).join(", ")} up to{" "}
              {info.max_upload_mb} MB
            </span>
          )}
        </UploadButton>
      </div>
    );
  }

  const ready = documents.filter((d) => d.status === "ready");
  return (
    <div className="m-auto w-full max-w-xl py-10">
      <h1 className="text-3xl font-semibold tracking-tight text-balance">
        What do you want to know?
      </h1>
      {ready.length > 0 && (
        <ul className="mt-6 divide-y divide-line border-y border-line">
          {starters(ready).map((question) => (
            <li key={question}>
              <button
                type="button"
                onClick={() => onAsk(question)}
                className="w-full px-1 py-3 text-left text-muted hover:text-ink"
              >
                {question}
              </button>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

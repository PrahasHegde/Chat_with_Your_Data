import type { Source } from "@/api/types";
import { plainPassage } from "./passage";

const WIDTH = 352;

interface Props {
  source: Source;
  /** Where the citation is on the screen. */
  anchor: DOMRect;
}

/** A glimpse of a cited passage, shown while pointing at its number. */
export function SourcePreview({ source, anchor }: Props) {
  const above = anchor.top > 220;
  const left = Math.max(12, Math.min(anchor.left - 24, window.innerWidth - WIDTH - 12));
  return (
    <div
      aria-hidden
      style={{
        width: WIDTH,
        left,
        ...(above ? { bottom: window.innerHeight - anchor.top + 8 } : { top: anchor.bottom + 8 }),
      }}
      className="pointer-events-none fixed z-40 max-w-[calc(100vw-1.5rem)] rounded-lg border border-line bg-surface px-4 py-3 text-sm shadow-lg"
    >
      <p className="truncate font-medium">
        {source.document_name}
        {source.page && <span className="font-normal text-muted">, page {source.page}</span>}
      </p>
      <p className="mt-1.5 line-clamp-6 leading-6 whitespace-pre-line text-muted">
        {plainPassage(source.text)}
      </p>
    </div>
  );
}

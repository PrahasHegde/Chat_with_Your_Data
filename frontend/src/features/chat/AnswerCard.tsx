import { Check, Copy } from "lucide-react";
import { type ReactNode, type RefObject, useState } from "react";
import { APP_NAME } from "@/brand";
import { useFeedback } from "@/components/Feedback";

interface Props {
  /** A few words beside the name, such as what the answer is based on. */
  note?: string;
  busy?: boolean;
  actions?: ReactNode;
  children: ReactNode;
  ref?: RefObject<HTMLElement | null>;
}

/** The frame around everything the model writes, so it is never mistaken for the documents. */
export function AnswerCard({ note, busy = false, actions, children, ref }: Props) {
  return (
    <article ref={ref} aria-busy={busy} className="rounded-2xl border border-line bg-surface">
      <header className="flex items-center gap-2 px-4 pt-4 text-sm sm:px-6 sm:pt-5">
        <img src="/favicon.svg" alt="" className="size-5" />
        <span className="font-semibold">{APP_NAME}</span>
        {note && <span className="truncate text-muted">{note}</span>}
      </header>
      <div className="px-4 pt-3 pb-5 sm:px-6">{children}</div>
      {actions && (
        <footer className="flex items-center gap-1 border-t border-line px-2 py-1.5 sm:px-4 print:hidden">
          {actions}
        </footer>
      )}
    </article>
  );
}

export const actionButton =
  "flex h-8 items-center gap-1.5 rounded-md px-2 text-sm text-muted hover:bg-raised hover:text-ink pointer-coarse:h-10";

/** Copies an answer with its formatting, so it can be pasted into a document or an email. */
export function CopyButton({
  markdown,
  card,
}: {
  markdown: string;
  card: RefObject<HTMLElement | null>;
}) {
  const [copied, setCopied] = useState(false);
  const { toast } = useFeedback();

  const copy = async () => {
    const formatted = card.current?.querySelector(".prose")?.cloneNode(true) as HTMLElement;
    for (const citation of formatted.querySelectorAll("button")) {
      citation.replaceWith(`[${citation.textContent}]`);
    }
    try {
      if (window.ClipboardItem) {
        const item = {
          "text/html": new Blob([formatted.innerHTML], { type: "text/html" }),
          "text/plain": new Blob([markdown], { type: "text/plain" }),
        };
        await navigator.clipboard.write([new ClipboardItem(item)]);
      } else {
        await navigator.clipboard.writeText(markdown);
      }
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {
      toast("The browser blocked copying. Select the text instead.", "error");
    }
  };

  const Icon = copied ? Check : Copy;
  return (
    <button type="button" onClick={copy} className={actionButton}>
      <Icon size={16} aria-hidden /> {copied ? "Copied" : "Copy"}
    </button>
  );
}

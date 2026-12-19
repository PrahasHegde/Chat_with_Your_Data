import { X } from "lucide-react";
import { createContext, type ReactNode, useCallback, useContext, useRef, useState } from "react";

interface Toast {
  id: number;
  message: string;
  tone: "info" | "error";
}

interface ConfirmOptions {
  title: string;
  body: string;
  action: string;
}

interface Feedback {
  toast: (message: string, tone?: Toast["tone"]) => void;
  /** Ask before something irreversible. Resolves to true if the person agrees. */
  confirm: (options: ConfirmOptions) => Promise<boolean>;
}

const FeedbackContext = createContext<Feedback | null>(null);

export function useFeedback() {
  const value = useContext(FeedbackContext);
  if (!value) throw new Error("useFeedback must be used inside FeedbackProvider");
  return value;
}

export function FeedbackProvider({ children }: { children: ReactNode }) {
  const [toasts, setToasts] = useState<Toast[]>([]);
  const [question, setQuestion] = useState<ConfirmOptions | null>(null);
  const dialog = useRef<HTMLDialogElement>(null);
  const resolve = useRef<(agreed: boolean) => void>(undefined);
  const nextId = useRef(0);

  const dismiss = useCallback((id: number) => setToasts((all) => all.filter((t) => t.id !== id)), []);

  const toast = useCallback<Feedback["toast"]>(
    (message, tone = "info") => {
      const id = nextId.current++;
      setToasts((all) => [...all.slice(-3), { id, message, tone }]);
      setTimeout(() => dismiss(id), tone === "error" ? 8000 : 4000);
    },
    [dismiss],
  );

  const confirm = useCallback<Feedback["confirm"]>((options) => {
    setQuestion(options);
    if (dialog.current) {
      dialog.current.returnValue = "";
      dialog.current.showModal();
    }
    return new Promise((done) => {
      resolve.current = done;
    });
  }, []);

  const [value] = useState<Feedback>(() => ({ toast, confirm }));

  return (
    <FeedbackContext value={value}>
      {children}

      <dialog
        ref={dialog}
        onClose={() => resolve.current?.(dialog.current?.returnValue === "yes")}
        aria-labelledby="confirm-title"
        className="m-auto w-[min(26rem,calc(100vw-2rem))] rounded-xl bg-surface p-6 text-ink shadow-xl"
      >
        <form method="dialog">
          <h2 id="confirm-title" className="text-lg font-semibold">
            {question?.title}
          </h2>
          <p className="mt-2 wrap-anywhere text-muted">{question?.body}</p>
          <div className="mt-6 flex justify-end gap-2">
            <button value="no" className="rounded-lg px-4 py-2 font-medium hover:bg-raised">
              Cancel
            </button>
            <button
              value="yes"
              className="rounded-lg bg-danger px-4 py-2 font-medium text-surface hover:opacity-90"
            >
              {question?.action}
            </button>
          </div>
        </form>
      </dialog>

      <div
        role="status"
        className="pointer-events-none fixed inset-x-4 top-4 z-50 flex flex-col items-center gap-2"
      >
        {toasts.map(({ id, message, tone }) => (
          <div
            key={id}
            className={`pointer-events-auto flex max-w-md items-start gap-3 rounded-lg border bg-surface py-2.5 pr-2 pl-4 text-sm shadow-lg ${
              tone === "error" ? "border-danger text-danger" : "border-line"
            }`}
          >
            <span className="wrap-anywhere">{message}</span>
            <button onClick={() => dismiss(id)} aria-label="Dismiss" className="rounded p-0.5">
              <X size={16} />
            </button>
          </div>
        ))}
      </div>
    </FeedbackContext>
  );
}

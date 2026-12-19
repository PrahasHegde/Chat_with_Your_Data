import { LoaderCircle, RotateCw, Sparkles } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { api } from "@/api/client";
import type { AnalysisRequest } from "@/api/types";
import { Answer } from "@/features/chat/Answer";
import { AnswerCard, actionButton, CopyButton } from "@/features/chat/AnswerCard";
import { useModel } from "@/features/chat/models";

interface Props {
  documentId: string;
  request: AnalysisRequest;
}

/** A model's reading of the figures on the page, written when asked for. */
export function Insights({ documentId, request }: Props) {
  const { model } = useModel();
  const [content, setContent] = useState("");
  const [state, setState] = useState<"idle" | "busy" | "done">("idle");
  const [error, setError] = useState("");
  const controller = useRef<AbortController>(null);
  const card = useRef<HTMLElement>(null);
  useEffect(() => () => controller.current?.abort(), []);

  const write = async () => {
    controller.current = new AbortController();
    const { signal } = controller.current;
    setState("busy");
    setContent("");
    setError("");
    let text = "";
    try {
      for await (const { event, data } of api.insights(documentId, { ...request, model }, signal)) {
        if (event === "token") setContent((text += data));
        if (event === "error") setError(data);
      }
    } catch (failure) {
      if (signal.aborted) return;
      setError((failure as Error).message);
    }
    setState(text ? "done" : "idle");
  };

  if (state === "idle") {
    return (
      <div className="flex flex-wrap items-center gap-x-4 gap-y-3 rounded-2xl border border-line bg-surface p-4 sm:px-6 print:hidden">
        <p className={`min-w-48 flex-1 ${error ? "text-danger" : "text-muted"}`}>
          {error || "Let AI read these figures and point out what matters."}
        </p>
        <button
          type="button"
          onClick={write}
          className="flex items-center gap-2 rounded-lg bg-primary px-4 py-2 font-medium text-on-primary"
        >
          <Sparkles size={16} aria-hidden /> Find insights
        </button>
      </div>
    );
  }

  return (
    <AnswerCard
      ref={card}
      note="on the figures below"
      busy={state === "busy"}
      actions={
        state === "done" && (
          <>
            <CopyButton markdown={content} card={card} />
            <button type="button" onClick={write} className={`${actionButton} ml-auto`}>
              <RotateCw size={16} aria-hidden /> Write again
            </button>
          </>
        )
      }
    >
      {content ? (
        <Answer content={content} sources={[]} streaming={state === "busy"} />
      ) : (
        <p role="status" className="flex items-center gap-2.5 text-muted">
          <LoaderCircle size={17} className="animate-spin" aria-hidden /> Reading the figures…
        </p>
      )}
      {error && <p className="mt-3 text-sm text-danger">{error}</p>}
    </AnswerCard>
  );
}

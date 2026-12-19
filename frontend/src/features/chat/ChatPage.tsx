import { useQueryClient } from "@tanstack/react-query";
import { LoaderCircle, RotateCw } from "lucide-react";
import { useEffect, useState } from "react";
import { Link, useNavigate, useParams } from "react-router";
import { api } from "@/api/client";
import { keys, useConversation, useInfo, useUpdateConversation } from "@/api/queries";
import type { ConversationDetail } from "@/api/types";
import { APP_NAME } from "@/brand";
import { useFeedback } from "@/components/Feedback";
import { useStored } from "@/components/useStored";
import { Answer } from "./Answer";
import { useAnswers } from "./AnswerProvider";
import { Composer } from "./Composer";
import { MessageRow } from "./MessageRow";
import { useStickToBottom } from "./useStickToBottom";
import { Welcome } from "./Welcome";

export function ChatPage() {
  const { id } = useParams();
  const { data: conversation, error, refetch } = useConversation(id);
  const { live, ask, regenerate, stop } = useAnswers();
  const { data: info } = useInfo();
  const { toast } = useFeedback();
  const client = useQueryClient();
  const navigate = useNavigate();
  const update = useUpdateConversation();

  // Before the first question there is no chat on the server to hold the scope.
  const [newScope, setNewScope] = useState<string[] | null>(null);
  const [storedModel, setModel] = useStored("model");
  const model = info?.models.find((m) => m === storedModel) ?? info?.models[0];

  const answer = id ? live[id] : undefined;
  const busy = answer !== undefined && answer.status !== "failed";
  const messages = conversation?.messages ?? [];
  const last = messages.at(-1);
  const { scroller, pin } = useStickToBottom(id, [messages.length, answer]);

  const title = conversation?.title;
  useEffect(() => {
    document.title = title ? `${title} | ${APP_NAME}` : APP_NAME;
  }, [title]);

  const send = async (question: string) => {
    pin();
    if (id) return ask(id, question, model);
    try {
      const created = await api.createConversation(newScope);
      client.setQueryData<ConversationDetail>(keys.conversation(created.id), {
        ...created,
        messages: [],
      });
      setNewScope(null);
      navigate(`/c/${created.id}`);
      await ask(created.id, question, model);
    } catch (failure) {
      toast((failure as Error).message, "error");
    }
  };

  const changeScope = (document_ids: string[] | null) => {
    if (!id) return setNewScope(document_ids);
    update.mutate({ id, document_ids }, { onError: (e) => toast(e.message, "error") });
  };

  if (id && error && !conversation) {
    return (
      <div className="m-auto p-6 text-center">
        <h1 className="text-xl font-semibold">This chat can't be opened</h1>
        <p className="mt-2 text-muted">{error.message}</p>
        <div className="mt-5 flex justify-center gap-5 font-medium text-primary">
          <button type="button" onClick={() => refetch()} className="underline underline-offset-4">
            Try again
          </button>
          <Link to="/" className="underline underline-offset-4">
            Start a new chat
          </Link>
        </div>
      </div>
    );
  }

  return (
    <>
      <div {...scroller} className="min-h-0 flex-1 overflow-y-auto">
        <div className="mx-auto flex min-h-full w-full max-w-3xl flex-col px-4 sm:px-6">
          {!id && <Welcome onAsk={send} />}
          {id && (
            <div className="space-y-8 py-8">
              {messages.map((message) => (
                <MessageRow
                  key={message.id}
                  message={message}
                  onRegenerate={
                    message === last && !busy ? () => regenerate(id, model) : undefined
                  }
                />
              ))}

              {answer && busy && (
                <div aria-busy="true">
                  {answer.content ? (
                    <Answer content={answer.content} sources={answer.sources} streaming />
                  ) : (
                    <p role="status" className="flex items-center gap-2.5 text-muted">
                      <LoaderCircle size={17} className="animate-spin" aria-hidden />
                      {answer.status === "searching"
                        ? "Searching your documents…"
                        : "Reading the relevant passages…"}
                    </p>
                  )}
                </div>
              )}

              {/* A question can also be left unanswered by a stop or a restart. */}
              {!busy && (answer?.error || last?.role === "user") && (
                <div
                  role="alert"
                  className="flex flex-wrap items-center gap-x-4 gap-y-2 rounded-lg border border-line bg-surface px-4 py-3 text-sm"
                >
                  <span className={`flex-1 ${answer?.error ? "text-danger" : "text-muted"}`}>
                    {answer?.error ?? "This question wasn't answered."}
                  </span>
                  {last && (
                    <button
                      type="button"
                      onClick={() => regenerate(id, model)}
                      className="flex items-center gap-1.5 font-medium"
                    >
                      <RotateCw size={15} aria-hidden /> Try again
                    </button>
                  )}
                </div>
              )}
            </div>
          )}
        </div>
      </div>

      <div className="mx-auto w-full max-w-3xl shrink-0 px-4 pb-4 sm:px-6 sm:pb-6">
        <Composer
          key={id ?? "new"}
          scope={id ? (conversation?.document_ids ?? null) : newScope}
          onScopeChange={changeScope}
          model={model}
          onModelChange={setModel}
          busy={busy}
          onSend={send}
          onStop={() => id && stop(id)}
        />
      </div>
    </>
  );
}

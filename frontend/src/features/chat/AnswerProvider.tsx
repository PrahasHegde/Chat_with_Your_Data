import { useQueryClient } from "@tanstack/react-query";
import { createContext, type ReactNode, useContext, useMemo, useRef, useState } from "react";
import { ApiError, api } from "@/api/client";
import { keys } from "@/api/queries";
import type { AnswerEvent, ConversationDetail, Message, Progress, Source } from "@/api/types";

/** An answer that is being generated, or that just failed. */
export interface LiveAnswer {
  status: "searching" | "writing" | "failed";
  content: string;
  sources: Source[];
  progress?: Progress;
  error?: string;
}

/** What came with the latest answer, shown until the next question. */
export interface Extras {
  questions: string[];
  /** The model that stood in for the chosen one. */
  standIn?: string;
}

interface Answers {
  live: Record<string, LiveAnswer | undefined>;
  extras: Record<string, Extras | undefined>;
  ask: (conversationId: string, question: string, model?: string) => Promise<void>;
  regenerate: (conversationId: string, model?: string) => Promise<void>;
  stop: (conversationId: string) => void;
}

const AnswersContext = createContext<Answers | null>(null);

export function useAnswers() {
  const value = useContext(AnswersContext);
  if (!value) throw new Error("useAnswers must be used inside AnswerProvider");
  return value;
}

/** Placeholder ids are negative so they never collide with saved messages. */
let placeholderId = -1;
const placeholder = (role: Message["role"], content: string, sources: Source[] = []): Message => ({
  id: placeholderId--,
  role,
  content,
  sources,
  created_at: new Date().toISOString(),
});

/** Drawing more often than this is wasted effort, which slower phones can't spare. */
const DRAW_MS = 60;

/** Wait until the page can be seen and the network has had a moment to come back. */
async function returned() {
  if (document.hidden) {
    await new Promise<void>((resolve) => {
      const check = () => {
        if (document.hidden) return;
        document.removeEventListener("visibilitychange", check);
        resolve();
      };
      document.addEventListener("visibilitychange", check);
    });
  }
  await new Promise((resolve) => setTimeout(resolve, 1000));
}

/** Owns streaming answers, so they carry on while other chats are open. */
export function AnswerProvider({ children }: { children: ReactNode }) {
  const client = useQueryClient();
  const [live, setLive] = useState<Answers["live"]>({});
  const [extras, setExtras] = useState<Answers["extras"]>({});
  const controllers = useRef(new Map<string, AbortController>());

  const actions = useMemo(() => {
    const setAnswer = (id: string, answer: LiveAnswer | undefined) =>
      setLive((all) => ({ ...all, [id]: answer }));

    const addExtras = (id: string, added: Partial<Extras>) =>
      setExtras((all) => ({ ...all, [id]: { questions: [], ...all[id], ...added } }));

    const editMessages = (id: string, edit: (messages: Message[]) => Message[]) =>
      client.setQueryData<ConversationDetail>(
        keys.conversation(id),
        (old) => old && { ...old, messages: edit(old.messages) },
      );

    async function run(
      id: string,
      start: (signal: AbortSignal) => AsyncGenerator<AnswerEvent>,
      prepare: (messages: Message[]) => Message[],
      resume?: (signal: AbortSignal) => AsyncGenerator<AnswerEvent>,
    ) {
      if (controllers.current.has(id)) return;
      const controller = new AbortController();
      controllers.current.set(id, controller);

      let content = "";
      let sources: Source[] = [];
      let progress: Progress | undefined;
      let drawing = 0;
      let interrupted = false;
      const fail = async (error: string) => {
        // The server kept the question and any partial answer; show exactly what it has.
        await client.invalidateQueries({ queryKey: keys.conversation(id) });
        setAnswer(id, { status: "failed", content: "", sources: [], error });
      };

      setAnswer(id, { status: "searching", content, sources });
      setExtras((all) => ({ ...all, [id]: undefined }));
      try {
        // A refetch finishing now would overwrite the question shown ahead of the server.
        await client.cancelQueries({ queryKey: keys.conversation(id) });
        editMessages(id, prepare);

        let finished = false;
        for await (const { event, data } of start(controller.signal)) {
          if (event === "status") {
            progress = data;
            setAnswer(id, { status: "searching", content, sources, progress });
          } else if (event === "notice") {
            addExtras(id, { standIn: data.model });
          } else if (event === "next") {
            addExtras(id, { questions: data });
          } else if (event === "sources") {
            sources = data;
            setAnswer(id, { status: "writing", content, sources, progress });
            // The question is recorded by now, so a new chat has its title.
            client.invalidateQueries({ queryKey: keys.conversations });
          } else if (event === "token") {
            content += data;
            drawing ||= window.setTimeout(() => {
              drawing = 0;
              setAnswer(id, { status: "writing", content, sources });
            }, DRAW_MS);
          } else if (event === "done" || event === "error") {
            finished = true;
            clearTimeout(drawing);
            if (event === "done") {
              editMessages(id, (messages) => [...messages, data]);
              // The first question also gave the chat its title.
              client.invalidateQueries({ queryKey: keys.conversation(id) });
              setAnswer(id, undefined);
            } else {
              await fail(data);
            }
          }
        }
        if (!finished) throw new Error("The connection was lost. Try again.");
      } catch (error) {
        clearTimeout(drawing);
        if (resume && !controller.signal.aborted && !(error instanceof ApiError)) {
          // Phones cut the connection when they lock or switch apps. Ask again, once.
          setAnswer(id, { status: "searching", content: "", sources: [] });
          await returned();
          interrupted = true;
        }
        if (controller.signal.aborted) {
          if (content) {
            const partial = placeholder("assistant", content, sources);
            editMessages(id, (messages) => [...messages, partial]);
          } else {
            // Stopping before anything was written keeps the answer being regenerated.
            client.invalidateQueries({ queryKey: keys.conversation(id) });
          }
          setAnswer(id, undefined);
        } else if (!interrupted) {
          const lost = !(error instanceof ApiError);
          await fail(lost ? "The connection was lost. Try again." : error.message);
        }
      } finally {
        controllers.current.delete(id);
        client.invalidateQueries({ queryKey: keys.conversations });
      }
      if (interrupted && !controller.signal.aborted) await run(id, resume!, (messages) => messages);
    }

    return {
      ask: (id: string, question: string, model?: string) => {
        const asked = placeholder("user", question);
        return run(
          id,
          (signal) => api.ask(id, question, model, signal),
          (messages) => [...messages, asked],
          (signal) => api.regenerate(id, model, signal),
        );
      },
      regenerate: (id: string, model?: string) =>
        run(
          id,
          (signal) => api.regenerate(id, model, signal),
          (messages) => (messages.at(-1)?.role === "assistant" ? messages.slice(0, -1) : messages),
          (signal) => api.regenerate(id, model, signal),
        ),
      stop: (id: string) => controllers.current.get(id)?.abort(),
    };
  }, [client]);

  const value = useMemo(() => ({ live, extras, ...actions }), [live, extras, actions]);
  return <AnswersContext value={value}>{children}</AnswersContext>;
}

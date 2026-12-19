import { useQueryClient } from "@tanstack/react-query";
import { createContext, type ReactNode, useContext, useMemo, useRef, useState } from "react";
import { api } from "@/api/client";
import { keys } from "@/api/queries";
import type { AnswerEvent, ConversationDetail, Message, Source } from "@/api/types";

/** An answer that is being generated, or that just failed. */
export interface LiveAnswer {
  status: "searching" | "writing" | "failed";
  content: string;
  sources: Source[];
  error?: string;
}

interface Answers {
  live: Record<string, LiveAnswer | undefined>;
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

/** Owns streaming answers, so they carry on while other chats are open. */
export function AnswerProvider({ children }: { children: ReactNode }) {
  const client = useQueryClient();
  const [live, setLive] = useState<Answers["live"]>({});
  const controllers = useRef(new Map<string, AbortController>());

  const actions = useMemo(() => {
    const setAnswer = (id: string, answer: LiveAnswer | undefined) =>
      setLive((all) => ({ ...all, [id]: answer }));

    const editMessages = (id: string, edit: (messages: Message[]) => Message[]) =>
      client.setQueryData<ConversationDetail>(
        keys.conversation(id),
        (old) => old && { ...old, messages: edit(old.messages) },
      );

    async function run(
      id: string,
      start: (signal: AbortSignal) => AsyncGenerator<AnswerEvent>,
      prepare: (messages: Message[]) => Message[],
    ) {
      if (controllers.current.has(id)) return;
      const controller = new AbortController();
      controllers.current.set(id, controller);

      let content = "";
      let sources: Source[] = [];
      let frame = 0;
      const fail = async (error: string) => {
        // The server kept the question and any partial answer; show exactly what it has.
        await client.invalidateQueries({ queryKey: keys.conversation(id) });
        setAnswer(id, { status: "failed", content: "", sources: [], error });
      };

      setAnswer(id, { status: "searching", content, sources });
      try {
        // A refetch finishing now would overwrite the question shown ahead of the server.
        await client.cancelQueries({ queryKey: keys.conversation(id) });
        editMessages(id, prepare);

        let finished = false;
        for await (const { event, data } of start(controller.signal)) {
          if (event === "sources") {
            sources = data;
            setAnswer(id, { status: "writing", content, sources });
            // The question is recorded by now, so a new chat has its title.
            client.invalidateQueries({ queryKey: keys.conversations });
          } else if (event === "token") {
            content += data;
            // Tokens arrive faster than the screen refreshes, so draw once per frame.
            frame ||= requestAnimationFrame(() => {
              frame = 0;
              setAnswer(id, { status: "writing", content, sources });
            });
          } else {
            finished = true;
            cancelAnimationFrame(frame);
            if (event === "done") {
              editMessages(id, (messages) => [...messages, data]);
              setAnswer(id, undefined);
            } else {
              await fail(data);
            }
          }
        }
        if (!finished) throw new Error("The connection was lost. Try again.");
      } catch (error) {
        cancelAnimationFrame(frame);
        if (controller.signal.aborted) {
          if (content) {
            const partial = placeholder("assistant", content, sources);
            editMessages(id, (messages) => [...messages, partial]);
          } else {
            // Stopping before anything was written keeps the answer being regenerated.
            client.invalidateQueries({ queryKey: keys.conversation(id) });
          }
          setAnswer(id, undefined);
        } else {
          await fail((error as Error).message);
        }
      } finally {
        controllers.current.delete(id);
        client.invalidateQueries({ queryKey: keys.conversations });
      }
    }

    return {
      ask: (id: string, question: string, model?: string) => {
        const asked = placeholder("user", question);
        return run(
          id,
          (signal) => api.ask(id, question, model, signal),
          (messages) => [...messages, asked],
        );
      },
      regenerate: (id: string, model?: string) =>
        run(
          id,
          (signal) => api.regenerate(id, model, signal),
          (messages) => (messages.at(-1)?.role === "assistant" ? messages.slice(0, -1) : messages),
        ),
      stop: (id: string) => controllers.current.get(id)?.abort(),
    };
  }, [client]);

  const value = useMemo(() => ({ live, ...actions }), [live, actions]);
  return <AnswersContext value={value}>{children}</AnswersContext>;
}

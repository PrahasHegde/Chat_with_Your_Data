import { Check, Copy, RotateCw } from "lucide-react";
import { useState } from "react";
import type { Message } from "@/api/types";
import { useFeedback } from "@/components/Feedback";
import { IconButton } from "@/components/IconButton";
import { Answer } from "./Answer";
import { QUESTION } from "./useStickToBottom";

interface Props {
  message: Message;
  onRegenerate?: () => void;
}

export function MessageRow({ message, onRegenerate }: Props) {
  const [copied, setCopied] = useState(false);
  const { toast } = useFeedback();

  if (message.role === "user") {
    return (
      <div
        {...{ [QUESTION]: true }}
        className="ml-auto w-fit max-w-[85%] rounded-2xl rounded-br-md bg-raised px-4 py-2.5 wrap-anywhere whitespace-pre-wrap"
      >
        {message.content}
      </div>
    );
  }

  const copy = async () => {
    try {
      await navigator.clipboard.writeText(message.content);
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {
      toast("The browser blocked copying. Select the text instead.", "error");
    }
  };

  return (
    <article>
      <Answer content={message.content} sources={message.sources} />
      <div className="mt-2 -ml-1.5 flex">
        <IconButton icon={copied ? Check : Copy} label="Copy answer" onClick={copy} />
        {onRegenerate && <IconButton icon={RotateCw} label="Answer again" onClick={onRegenerate} />}
      </div>
    </article>
  );
}

import { ArrowUp, Square } from "lucide-react";
import { type FormEvent, type KeyboardEvent, useLayoutEffect, useRef, useState } from "react";
import { useDocuments, useInfo } from "@/api/queries";
import { isTouch } from "@/components/device";
import { Select } from "@/components/Select";
import { ScopePicker } from "./ScopePicker";

interface Props {
  scope: string[] | null;
  onScopeChange: (scope: string[] | null) => void;
  model: string | undefined;
  onModelChange: (model: string) => void;
  busy: boolean;
  onSend: (question: string) => void;
  onStop: () => void;
}

export function Composer({
  scope,
  onScopeChange,
  model,
  onModelChange,
  busy,
  onSend,
  onStop,
}: Props) {
  const [text, setText] = useState("");
  const input = useRef<HTMLTextAreaElement>(null);

  // Grow with the text where the browser can't do that by itself.
  useLayoutEffect(() => {
    if (CSS.supports("field-sizing", "content")) return;
    const { style, scrollHeight } = input.current!;
    style.height = text ? `${scrollHeight}px` : "";
  }, [text]);

  const { data: info } = useInfo();
  const { data: documents = [] } = useDocuments();
  const ready = documents.filter((d) => d.status === "ready");
  const searchable = scope === null ? ready : ready.filter((d) => scope.includes(d.id));
  const indexing = documents.some((d) => d.status === "queued" || d.status === "processing");
  const canSend = !busy && searchable.length > 0 && text.trim() !== "";

  let placeholder = "Ask about your documents";
  if (ready.length === 0) {
    placeholder = indexing
      ? "You can ask as soon as a document has been read"
      : "Add a document to start asking";
  } else if (searchable.length === 0) {
    placeholder = "Choose at least one document to ask about";
  }

  const submit = (event?: FormEvent) => {
    event?.preventDefault();
    if (!canSend) return;
    onSend(text.trim());
    setText("");
    if (isTouch) input.current?.blur(); // make room for the answer
  };

  const onKeyDown = (event: KeyboardEvent) => {
    // isComposing: Enter is confirming an input method suggestion, not sending. On-screen keyboards
    // have no Shift+Enter, so there Enter starts a new line and the button sends.
    if (isTouch) return;
    if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
      event.preventDefault();
      submit();
    }
  };

  return (
    <form
      onSubmit={submit}
      className="rounded-2xl border border-line bg-surface p-2 shadow-sm focus-within:border-muted"
    >
      <textarea
        ref={input}
        autoFocus={!isTouch} // would open the on-screen keyboard
        rows={1}
        value={text}
        maxLength={8000}
        aria-label="Your question"
        placeholder={placeholder}
        onChange={(event) => setText(event.target.value)}
        onKeyDown={onKeyDown}
        className="field-sizing-content block max-h-48 min-h-11 w-full resize-none bg-transparent px-2.5 py-2 outline-none placeholder:text-muted"
      />
      <div className="flex items-center gap-1">
        <ScopePicker documents={ready} value={scope} onChange={onScopeChange} disabled={busy} />
        <span className="flex-1" />
        {info && info.models.length > 1 && (
          <Select
            aria-label="Model"
            value={model}
            onChange={(event) => onModelChange(event.target.value)}
            className="h-8 max-w-52 rounded-md pl-1 text-sm text-muted hover:text-ink pointer-coarse:h-10"
          >
            {info.models.map((id) => (
              <option key={id} value={id}>
                {id.split("/").at(-1)}
              </option>
            ))}
          </Select>
        )}
        {busy ? (
          <button
            type="button"
            onClick={onStop}
            aria-label="Stop answering"
            title="Stop answering"
            className="grid size-9 shrink-0 pointer-coarse:size-11 place-items-center rounded-lg bg-primary text-on-primary"
          >
            <Square size={14} fill="currentColor" aria-hidden />
          </button>
        ) : (
          <button
            type="submit"
            disabled={!canSend}
            aria-label="Send"
            title="Send"
            className="grid size-9 shrink-0 pointer-coarse:size-11 place-items-center rounded-lg bg-primary text-on-primary disabled:opacity-35"
          >
            <ArrowUp size={18} aria-hidden />
          </button>
        )}
      </div>
    </form>
  );
}

import { ChevronDown, Files } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import type { Document } from "@/api/types";

interface Props {
  documents: Document[];
  /** null means every document. */
  value: string[] | null;
  onChange: (value: string[] | null) => void;
  disabled?: boolean;
}

/** Chooses which documents a chat may draw on. */
export function ScopePicker({ documents, value, onChange, disabled }: Props) {
  const [open, setOpen] = useState(false);
  const root = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!open) return;
    const close = (event: Event) => {
      const outside = !root.current?.contains(event.target as Node);
      if (event instanceof KeyboardEvent ? event.key === "Escape" : outside) setOpen(false);
    };
    document.addEventListener("pointerdown", close);
    document.addEventListener("keydown", close);
    return () => {
      document.removeEventListener("pointerdown", close);
      document.removeEventListener("keydown", close);
    };
  }, [open]);

  const only = value?.length === 1 ? documents.find((d) => d.id === value[0]) : undefined;
  const label =
    value === null
      ? "All documents"
      : (only?.name ?? (value.length ? `${value.length} documents` : "No documents"));

  const toggle = (id: string) => {
    const selected = value ?? [];
    onChange(selected.includes(id) ? selected.filter((i) => i !== id) : [...selected, id]);
  };

  return (
    <div ref={root} className="relative min-w-0">
      <button
        type="button"
        disabled={disabled}
        aria-expanded={open}
        onClick={() => setOpen(!open)}
        className="flex h-8 max-w-full pointer-coarse:h-10 items-center gap-1.5 rounded-md px-2 text-sm text-muted hover:bg-raised hover:text-ink disabled:opacity-50"
      >
        <Files size={15} className="shrink-0" aria-hidden />
        <span className="truncate">{label}</span>
        <ChevronDown size={14} className="shrink-0" aria-hidden />
      </button>
      {open && (
        <fieldset className="absolute bottom-10 left-0 z-20 max-h-72 w-72 max-w-[80vw] overflow-y-auto rounded-xl border border-line bg-surface p-1.5 shadow-lg">
          <legend className="sr-only">Documents to search</legend>
          <label className="flex items-center gap-2.5 rounded-md px-2 py-1.5 pointer-coarse:py-2.5 text-sm font-medium hover:bg-raised">
            <input
              type="checkbox"
              checked={value === null}
              onChange={() => onChange(value === null ? [] : null)}
              className="accent-primary"
            />
            All documents
          </label>
          <div className="my-1.5 border-t border-line" />
          {documents.map(({ id, name }) => (
            <label
              key={id}
              className="flex items-center gap-2.5 rounded-md px-2 py-1.5 pointer-coarse:py-2.5 text-sm hover:bg-raised"
            >
              <input
                type="checkbox"
                checked={value?.includes(id) ?? false}
                onChange={() => toggle(id)}
                className="shrink-0 accent-primary"
              />
              <span className="truncate">{name}</span>
            </label>
          ))}
        </fieldset>
      )}
    </div>
  );
}

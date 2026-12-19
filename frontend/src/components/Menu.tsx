import { type ReactNode, type RefObject, useEffect, useRef, useState } from "react";

/** Close something when the person clicks elsewhere or presses Escape. */
export function useDismiss(open: boolean, close: () => void, root: RefObject<HTMLElement | null>) {
  const onDismiss = useRef(close);
  onDismiss.current = close;
  useEffect(() => {
    if (!open) return;
    const dismiss = (event: Event) => {
      const outside = !root.current?.contains(event.target as Node);
      if (event instanceof KeyboardEvent ? event.key === "Escape" : outside) onDismiss.current();
    };
    document.addEventListener("pointerdown", dismiss);
    document.addEventListener("keydown", dismiss);
    return () => {
      document.removeEventListener("pointerdown", dismiss);
      document.removeEventListener("keydown", dismiss);
    };
  }, [open, root]);
}

interface Props {
  /** What the button shows. */
  trigger: ReactNode;
  label: string;
  triggerClass: string;
  /** Which edge of the button the menu lines up with. */
  align?: "left" | "right";
  width?: string;
  children: ReactNode;
}

/** A button that opens a list of choices above it. Choosing one closes it. */
export function Menu({
  trigger,
  label,
  triggerClass,
  align = "left",
  width = "w-56",
  children,
}: Props) {
  const [open, setOpen] = useState(false);
  const root = useRef<HTMLDivElement>(null);
  useDismiss(open, () => setOpen(false), root);
  return (
    <div ref={root} className="relative min-w-0 print:hidden">
      <button
        type="button"
        aria-expanded={open}
        aria-label={label}
        title={label}
        onClick={() => setOpen(!open)}
        className={triggerClass}
      >
        {trigger}
      </button>
      {open && (
        <div
          onClick={() => setOpen(false)}
          className={`absolute bottom-full z-20 mb-1.5 max-w-[85vw] rounded-xl border border-line bg-surface p-1.5 shadow-lg ${width} ${align === "left" ? "left-0" : "right-0"}`}
        >
          {children}
        </div>
      )}
    </div>
  );
}

export const menuItem =
  "flex w-full items-center gap-2.5 rounded-md px-2.5 py-2 text-left text-sm hover:bg-raised pointer-coarse:py-3";

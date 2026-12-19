import { useEffect, useRef } from "react";

/** On screens where an overlay covers the page, let the back button or gesture close it. */
export function useBackToClose(open: boolean, close: () => void, covers: string) {
  const onBack = useRef(close);
  onBack.current = close;

  useEffect(() => {
    if (!open || !window.matchMedia(covers).matches) return;
    const overlay = crypto.getRandomValues(new Uint32Array(1))[0];
    history.pushState({ ...history.state, overlay }, "");
    const popped = () => onBack.current();
    window.addEventListener("popstate", popped);
    return () => {
      window.removeEventListener("popstate", popped);
      // Closed in another way: drop the entry, unless a link or another overlay has already added
      // one after it.
      setTimeout(() => {
        if (history.state?.overlay === overlay) history.back();
      });
    };
  }, [open, covers]);
}

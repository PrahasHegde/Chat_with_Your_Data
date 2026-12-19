import { useEffect, useLayoutEffect, useRef } from "react";

const MARGIN = 20;

/** Marks the messages that should stay in view while what follows them grows. */
export const QUESTION = "data-question";

function follow(box: HTMLElement) {
  const question = [...box.querySelectorAll(`[${QUESTION}]`)].at(-1);
  const start = question
    ? question.getBoundingClientRect().top - box.getBoundingClientRect().top + box.scrollTop
    : Infinity;
  box.scrollTo({ top: Math.min(box.scrollHeight, start - MARGIN) });
}

/**
 * Keep a scroll container at the bottom as `content` changes, unless the reader has scrolled up.
 * It stops once the last question is at the top, so that a long answer is read from its start.
 * Changing `id` starts again.
 */
export function useStickToBottom(id: unknown, content: unknown[]) {
  const ref = useRef<HTMLDivElement>(null);
  const pinned = useRef(true);
  const pin = () => {
    pinned.current = true;
  };

  useLayoutEffect(pin, [id]);
  useLayoutEffect(() => {
    if (pinned.current) follow(ref.current!);
  }, [id, ...content]);

  // The visible part also changes when a phone is turned or its keyboard opens.
  useEffect(() => {
    const observer = new ResizeObserver(() => {
      if (pinned.current) follow(ref.current!);
    });
    observer.observe(ref.current!);
    return () => observer.disconnect();
  }, []);

  const onScroll = () => {
    const { scrollHeight, scrollTop, clientHeight } = ref.current!;
    pinned.current = scrollHeight - scrollTop - clientHeight < 80;
  };
  return { scroller: { ref, onScroll }, pin };
}

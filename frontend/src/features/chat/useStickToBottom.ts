import { useLayoutEffect, useRef } from "react";

/**
 * Keep a scroll container at the bottom as `content` changes, unless the reader has scrolled up.
 * Changing `id` starts again at the bottom.
 */
export function useStickToBottom(id: unknown, content: unknown[]) {
  const ref = useRef<HTMLDivElement>(null);
  const pinned = useRef(true);
  const pin = () => {
    pinned.current = true;
  };

  useLayoutEffect(pin, [id]);
  useLayoutEffect(() => {
    if (pinned.current) ref.current?.scrollTo({ top: ref.current.scrollHeight });
  }, [id, ...content]);

  const onScroll = () => {
    const { scrollHeight, scrollTop, clientHeight } = ref.current!;
    pinned.current = scrollHeight - scrollTop - clientHeight < 80;
  };
  return { scroller: { ref, onScroll }, pin };
}

import { useState } from "react";

/** Storage can be turned off or full, in which case the state lasts until the page closes. */
function attempt<T>(use: () => T): T | null {
  try {
    return use();
  } catch {
    return null;
  }
}

/** State that is remembered in this browser. */
export function useStored(key: string) {
  const [value, setValue] = useState(() => attempt(() => localStorage.getItem(key)));
  const store = (next: string) => {
    attempt(() => localStorage.setItem(key, next));
    setValue(next);
  };
  return [value, store] as const;
}

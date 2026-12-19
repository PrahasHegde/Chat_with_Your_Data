import { useState } from "react";

/** State that is remembered in this browser. */
export function useStored(key: string) {
  const [value, setValue] = useState(() => localStorage.getItem(key));
  const store = (next: string) => {
    localStorage.setItem(key, next);
    setValue(next);
  };
  return [value, store] as const;
}

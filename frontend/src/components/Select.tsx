import { ChevronDown } from "lucide-react";
import type { ComponentProps } from "react";

/** A native menu that looks the same in every browser. */
export function Select({ className = "", ...props }: ComponentProps<"select">) {
  return (
    <span className="relative inline-flex min-w-0 items-center">
      <select {...props} className={`min-w-0 appearance-none truncate pr-6 ${className}`} />
      <ChevronDown size={14} className="pointer-events-none absolute right-1.5" aria-hidden />
    </span>
  );
}

import type { LucideIcon } from "lucide-react";
import type { ComponentProps } from "react";

interface Props extends ComponentProps<"button"> {
  icon: LucideIcon;
  label: string;
}

export function IconButton({ icon: Icon, label, className = "", ...props }: Props) {
  return (
    <button
      type="button"
      aria-label={label}
      title={label}
      className={`grid size-8 shrink-0 pointer-coarse:size-10 place-items-center rounded-md text-muted hover:bg-raised hover:text-ink disabled:opacity-40 ${className}`}
      {...props}
    >
      <Icon size={17} aria-hidden />
    </button>
  );
}

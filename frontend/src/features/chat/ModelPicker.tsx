import { Check, ChevronDown } from "lucide-react";
import { Menu, menuItem } from "@/components/Menu";
import { describeModel } from "./models";

interface Props {
  models: string[];
  value: string | undefined;
  onChange: (model: string) => void;
}

export function ModelPicker({ models, value, onChange }: Props) {
  if (!value || models.length < 2) return null;
  return (
    <Menu
      label="Choose a model"
      align="right"
      width="w-72"
      triggerClass="flex h-8 max-w-full items-center gap-1.5 rounded-md px-2 text-sm text-muted hover:bg-raised hover:text-ink pointer-coarse:h-10"
      trigger={
        <>
          <span className="truncate">{describeModel(value).name}</span>
          <ChevronDown size={14} className="shrink-0" aria-hidden />
        </>
      }
    >
      {models.map((id) => {
        const { name, hint } = describeModel(id);
        return (
          <button
            key={id}
            type="button"
            aria-pressed={id === value}
            onClick={() => onChange(id)}
            className={menuItem}
          >
            <span className="min-w-0 flex-1">
              <span className="block truncate font-medium">{name}</span>
              {hint && <span className="block text-muted">{hint}</span>}
            </span>
            {id === value && <Check size={16} className="shrink-0 text-primary" aria-hidden />}
          </button>
        );
      })}
    </Menu>
  );
}

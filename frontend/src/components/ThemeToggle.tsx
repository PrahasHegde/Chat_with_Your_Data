import { Moon, Sun } from "lucide-react";
import { useState } from "react";
import { IconButton } from "./IconButton";

export function ThemeToggle() {
  const root = document.documentElement;
  const [theme, setTheme] = useState(root.dataset.theme);
  const next = theme === "dark" ? "light" : "dark";
  return (
    <IconButton
      icon={theme === "dark" ? Sun : Moon}
      label={`Use ${next} theme`}
      onClick={() => {
        root.dataset.theme = next;
        localStorage.setItem("theme", next);
        setTheme(next);
      }}
    />
  );
}

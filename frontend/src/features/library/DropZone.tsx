import { type ReactNode, useEffect, useState } from "react";
import { useUpload } from "./useUpload";

const hasFiles = (event: DragEvent) => event.dataTransfer?.types.includes("Files") ?? false;

/** Lets files be dropped anywhere in the window. */
export function DropZone({ children }: { children: ReactNode }) {
  const [active, setActive] = useState(false);
  const upload = useUpload();

  useEffect(() => {
    const over = (event: DragEvent) => {
      if (!hasFiles(event)) return;
      event.preventDefault();
      setActive(true);
    };
    const leave = (event: DragEvent) => {
      if (event.relatedTarget === null) setActive(false);
    };
    const drop = (event: DragEvent) => {
      if (!hasFiles(event)) return;
      event.preventDefault();
      setActive(false);
      upload([...event.dataTransfer!.files]);
    };
    window.addEventListener("dragover", over);
    window.addEventListener("dragleave", leave);
    window.addEventListener("drop", drop);
    return () => {
      window.removeEventListener("dragover", over);
      window.removeEventListener("dragleave", leave);
      window.removeEventListener("drop", drop);
    };
  }, [upload]);

  return (
    <>
      {children}
      {active && (
        <div className="pointer-events-none fixed inset-0 z-40 grid place-items-center bg-canvas/90 p-4">
          <div className="grid size-full place-items-center rounded-2xl border-2 border-dashed border-primary text-xl font-semibold">
            Drop to add to your library
          </div>
        </div>
      )}
    </>
  );
}

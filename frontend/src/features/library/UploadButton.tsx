import { type ReactNode, useRef } from "react";
import { useInfo } from "@/api/queries";
import { useUpload } from "./useUpload";

export function UploadButton({ className, children }: { className: string; children: ReactNode }) {
  const input = useRef<HTMLInputElement>(null);
  const { data: info } = useInfo();
  const upload = useUpload();
  return (
    <>
      <button type="button" onClick={() => input.current?.click()} className={className}>
        {children}
      </button>
      <input
        ref={input}
        type="file"
        multiple
        hidden
        data-testid="file-input"
        accept={info?.extensions.join(",")}
        onChange={(event) => {
          // Copy first: clearing the value, so the same file can be picked again, empties the list.
          const files = [...(event.target.files ?? [])];
          event.target.value = "";
          upload(files);
        }}
      />
    </>
  );
}

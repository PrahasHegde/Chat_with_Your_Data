import { FileSpreadsheet, FileText, LoaderCircle, Plus, RotateCw, Trash2, TriangleAlert } from "lucide-react";
import { useDeleteDocument, useDocuments, useRetryDocument } from "@/api/queries";
import type { Document } from "@/api/types";
import { useFeedback } from "@/components/Feedback";
import { IconButton } from "@/components/IconButton";
import { isSpreadsheet } from "@/features/data/format";
import { useSourcePanel } from "@/features/sources/SourcePanel";
import { UploadButton } from "./UploadButton";

export function Library({ onNavigate }: { onNavigate: () => void }) {
  const { data: documents, isSuccess } = useDocuments();
  return (
    <section
      aria-labelledby="library-title"
      className="flex max-h-[50%] min-h-32 flex-col border-t border-line pt-2 pb-3"
    >
      <div className="flex items-center justify-between px-5 pb-1">
        <h2 id="library-title" className="text-sm font-medium text-muted">
          Documents
        </h2>
        <UploadButton className="-mr-2 flex items-center gap-1 rounded-md px-2 py-1 text-sm font-medium text-primary hover:bg-raised">
          <Plus size={15} aria-hidden /> Add
        </UploadButton>
      </div>
      {isSuccess && documents.length === 0 && (
        <p className="px-5 text-sm text-muted">Add files, or drop them anywhere.</p>
      )}
      <ul className="overflow-y-auto px-3">
        {documents?.map((document) => (
          <DocumentRow key={document.id} document={document} onNavigate={onNavigate} />
        ))}
      </ul>
    </section>
  );
}

function DocumentRow({ document, onNavigate }: { document: Document; onNavigate: () => void }) {
  const { toast, confirm } = useFeedback();
  const { open } = useSourcePanel();
  const remove = useDeleteDocument();
  const retry = useRetryDocument();
  const { id, name, status } = document;
  const onError = (error: Error) => toast(error.message, "error");

  const askToDelete = async () => {
    const agreed = await confirm({
      title: "Delete this document?",
      body: `“${name}” will be permanently removed from your library. Existing answers keep their quotes.`,
      action: "Delete document",
    });
    if (agreed) remove.mutate(id, { onError });
  };

  return (
    <li className="group flex items-center rounded-md pr-1 hover:bg-raised">
      <button
        type="button"
        title={name}
        onClick={() => {
          open({ documentId: id, name, page: null });
          onNavigate();
        }}
        className="flex min-w-0 flex-1 items-center gap-2.5 rounded-md px-2 py-1.5 text-left"
      >
        <StatusIcon document={document} />
        <span className="min-w-0">
          <span className="block truncate text-sm">{name}</span>
          <span className={`block text-xs ${status === "failed" ? "text-danger" : "text-muted"}`}>
            {describe(document)}
          </span>
        </span>
      </button>
      <span className="hidden group-focus-within:flex group-hover:flex pointer-coarse:flex">
        {status === "failed" && (
          <IconButton
            icon={RotateCw}
            label={`Retry ${name}`}
            onClick={() => retry.mutate(id, { onError })}
            className="size-7"
          />
        )}
        <IconButton
          icon={Trash2}
          label={`Delete ${name}`}
          onClick={askToDelete}
          className="size-7"
        />
      </span>
    </li>
  );
}

function StatusIcon({ document: { status, extension } }: { document: Document }) {
  const props = { size: 17, "aria-hidden": true };
  if (status === "ready") {
    const Icon = isSpreadsheet(extension) ? FileSpreadsheet : FileText;
    return <Icon {...props} className="shrink-0 text-muted" />;
  }
  if (status === "failed") return <TriangleAlert {...props} className="shrink-0 text-danger" />;
  return <LoaderCircle {...props} className="shrink-0 animate-spin text-muted" />;
}

function describe({ status, error, page_count, size }: Document) {
  switch (status) {
    case "queued":
      return "Waiting to be read";
    case "processing":
      return "Reading…";
    case "failed":
      return error ?? "Could not be read";
    case "ready":
      if (page_count) return `${page_count} ${page_count === 1 ? "page" : "pages"}`;
      return size < 1024 * 1024
        ? `${Math.max(1, Math.round(size / 1024))} KB`
        : `${(size / 1024 / 1024).toFixed(1)} MB`;
  }
}

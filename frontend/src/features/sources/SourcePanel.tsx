import { ChartColumn, ExternalLink, X } from "lucide-react";
import { createContext, type ReactNode, useContext, useMemo, useState } from "react";
import { Link } from "react-router";
import { api } from "@/api/client";
import { useDocuments } from "@/api/queries";
import type { QueryResult } from "@/api/types";
import { isTouch } from "@/components/device";
import { IconButton } from "@/components/IconButton";
import { useBackToClose } from "@/components/useBackToClose";
import { isSpreadsheet } from "@/features/data/format";
import { ResultView } from "@/features/data/ResultView";
import { TablePreview } from "@/features/data/TablePreview";
import { plainPassage } from "./passage";

export interface OpenSource {
  documentId: string;
  name: string;
  page: number | null;
  /** The cited passage; absent when a document is opened from the library. */
  passage?: string;
  /** The cited calculation, shown instead of a file. */
  query?: QueryResult;
}

interface PanelState {
  source: OpenSource | null;
  open: (source: OpenSource) => void;
  close: () => void;
}

const PanelContext = createContext<PanelState | null>(null);

export function useSourcePanel() {
  const value = useContext(PanelContext);
  if (!value) throw new Error("useSourcePanel must be used inside SourcePanelProvider");
  return value;
}

export function SourcePanelProvider({ children }: { children: ReactNode }) {
  const [source, setSource] = useState<OpenSource | null>(null);
  const value = useMemo(
    () => ({ source, open: setSource, close: () => setSource(null) }),
    [source],
  );
  return <PanelContext value={value}>{children}</PanelContext>;
}

export function SourcePanel() {
  const { source, close } = useSourcePanel();
  const { data: documents } = useDocuments();
  useBackToClose(source !== null, close, "(width < 80rem)");
  if (!source) return null;

  const { documentId, name, page, passage, query } = source;
  const document = documents?.find((d) => d.id === documentId);
  const url = api.documentUrl(documentId, page);
  const spreadsheet = document !== undefined && isSpreadsheet(document.extension);
  // Phones and tablets show at most the first page of a PDF inside another page.
  const ownViewer = document?.extension === ".pdf" && (isTouch || !navigator.pdfViewerEnabled);
  const embeddable = document && !spreadsheet && !ownViewer && document.extension !== ".docx";

  return (
    <aside
      aria-label="Source"
      onKeyDown={(event) => event.key === "Escape" && close()}
      className="fixed inset-0 z-30 flex flex-col border-line bg-surface pt-[env(safe-area-inset-top)] pb-[env(safe-area-inset-bottom)] xl:static xl:w-[min(38vw,40rem)] xl:shrink-0 xl:border-l"
    >
      <header className="flex h-14 shrink-0 items-center gap-1 border-b border-line pr-3 pl-5">
        <h2 className="min-w-0 flex-1 truncate font-medium" title={name}>
          {name}
          {page && <span className="font-normal text-muted">, page {page}</span>}
        </h2>
        {spreadsheet && (
          <Link
            to={`/analytics/${documentId}`}
            onClick={close}
            aria-label="Open in Analytics"
            title="Open in Analytics"
            className="grid size-8 place-items-center rounded-md text-muted hover:bg-raised hover:text-ink pointer-coarse:size-10"
          >
            <ChartColumn size={17} aria-hidden />
          </Link>
        )}
        {document && (
          <a
            href={url}
            target="_blank"
            rel="noreferrer"
            aria-label="Open file in a new tab"
            title="Open file in a new tab"
            className="grid size-8 place-items-center pointer-coarse:size-10 rounded-md text-muted hover:bg-raised hover:text-ink"
          >
            <ExternalLink size={17} aria-hidden />
          </a>
        )}
        <IconButton autoFocus icon={X} label="Close source" onClick={close} />
      </header>

      {passage && (
        <blockquote
          tabIndex={0}
          className={`overflow-y-auto px-5 py-4 text-[0.95rem] leading-7 whitespace-pre-line ${embeddable || spreadsheet ? "max-h-[35%] shrink-0" : "flex-1"}`}
        >
          <span className="box-decoration-clone bg-mark px-1 py-0.5 text-on-mark">
            {plainPassage(passage)}
          </span>
        </blockquote>
      )}

      {query ? (
        <ResultView result={query} />
      ) : spreadsheet ? (
        document.status === "ready" && <TablePreview key={documentId} documentId={documentId} />
      ) : embeddable ? (
        // The key forces a reload: browsers ignore a change to only the #page part of a PDF URL.
        <iframe
          key={url}
          src={url}
          title={name}
          className={`min-h-0 w-full flex-1 border-t border-line ${document.extension === ".pdf" ? "" : "bg-white"}`}
        />
      ) : ownViewer ? (
        <a
          href={url}
          target="_blank"
          rel="noreferrer"
          className="m-5 flex items-center justify-center gap-2 rounded-lg border border-line py-3 font-medium text-primary"
        >
          <ExternalLink size={17} aria-hidden />
          {page ? `Open the PDF at page ${page}` : "Open the PDF"}
        </a>
      ) : (
        <p className="p-5 text-sm text-muted">
          {document
            ? "Word documents can't be previewed here. Open the file to read it in full."
            : documents && "This document has since been deleted from your library."}
        </p>
      )}
    </aside>
  );
}

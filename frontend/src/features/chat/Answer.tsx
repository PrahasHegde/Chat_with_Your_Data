import { memo, useState } from "react";
import Markdown, { type Components } from "react-markdown";
import remarkGfm from "remark-gfm";
import type { Source } from "@/api/types";
import { ResultCard } from "@/features/data/ResultCard";
import { useSourcePanel } from "@/features/sources/SourcePanel";
import { SourcePreview } from "@/features/sources/SourcePreview";
import { citationNumber, citedSources, groupByDocument, remarkCitations } from "./citations";

const label = ({ document_name, page }: Source) =>
  page ? `${document_name}, page ${page}` : document_name;

interface Props {
  content: string;
  sources: Source[];
  streaming?: boolean;
}

/** A model answer with clickable citations and the list of sources it used. */
export const Answer = memo(function Answer({ content, sources, streaming = false }: Props) {
  const { open } = useSourcePanel();
  const [preview, setPreview] = useState<{ source: Source; anchor: DOMRect } | null>(null);
  const show = (source: Source) =>
    open({
      documentId: source.document_id,
      name: source.document_name,
      page: source.page,
      passage: source.query ? undefined : source.text,
      query: source.query ?? undefined,
    });

  const components: Components = {
    a({ href, children }) {
      const number = citationNumber(href);
      const source = sources.find((s) => s.index === number);
      if (!source) {
        return (
          <a href={href} target="_blank" rel="noreferrer">
            {children}
          </a>
        );
      }
      return (
        <button
          type="button"
          onClick={() => {
            setPreview(null);
            show(source);
          }}
          onPointerEnter={(event) =>
            event.pointerType === "mouse" &&
            setPreview({ source, anchor: event.currentTarget.getBoundingClientRect() })
          }
          onPointerLeave={() => setPreview(null)}
          aria-label={`Source ${number}: ${label(source)}`}
          className="mx-0.5 min-w-5 rounded-sm bg-mark px-1 text-[0.78em] leading-5 pointer-coarse:min-w-7 pointer-coarse:leading-6 font-semibold text-on-mark tabular-nums hover:brightness-95"
        >
          {number}
        </button>
      );
    },
    table: ({ children }) => (
      <div className="table-scroll">
        <table>{children}</table>
      </div>
    ),
  };

  const cited = streaming ? [] : citedSources(content, sources);
  const groups = groupByDocument(cited);
  return (
    <div onWheel={() => preview && setPreview(null)}>
      {preview && <SourcePreview {...preview} />}
      <div className="prose">
        <Markdown
          remarkPlugins={[remarkGfm, [remarkCitations, { count: sources.length }]]}
          components={components}
          // A document could trick the model into an image URL that leaks text when it loads.
          disallowedElements={["img"]}
        >
          {content}
        </Markdown>
      </div>
      {!streaming &&
        sources.map(
          (source) =>
            source.query && (
              <ResultCard key={source.index} result={source.query} onOpen={() => show(source)} />
            ),
        )}
      {cited.length > 0 && (
        <>
          <h3 className="mt-6 mb-2 text-sm font-medium text-muted">Sources</h3>
          <ul aria-label="Sources" className="flex flex-wrap gap-2">
            {groups.map((group) => (
              <li
                key={group[0]!.index}
                className="flex max-w-full flex-wrap items-center gap-1 rounded-md border border-line bg-surface py-1 pr-2.5 pl-1 text-sm"
              >
                {group.map((source) => (
                  <button
                    key={source.index}
                    type="button"
                    onClick={() => show(source)}
                    title={label(source)}
                    aria-label={`Open source ${source.index}: ${label(source)}`}
                    className="min-w-5 rounded-sm bg-mark px-1 text-xs leading-5 font-semibold text-on-mark tabular-nums hover:brightness-95 pointer-coarse:min-w-8 pointer-coarse:leading-8"
                  >
                    {source.index}
                  </button>
                ))}
                <button
                  type="button"
                  onClick={() => show(group[0]!)}
                  className="ml-1 min-w-0 truncate text-left hover:underline pointer-coarse:py-1.5"
                >
                  {group[0]!.document_name}
                </button>
                {group[0]!.query && <span className="shrink-0 text-muted">calculated</span>}
              </li>
            ))}
          </ul>
        </>
      )}
    </div>
  );
});

import { memo } from "react";
import Markdown, { type Components } from "react-markdown";
import remarkGfm from "remark-gfm";
import type { Source } from "@/api/types";
import { ResultCard } from "@/features/data/ResultCard";
import { useSourcePanel } from "@/features/sources/SourcePanel";
import { citationNumber, citedSources, remarkCitations } from "./citations";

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
          onClick={() => show(source)}
          title={label(source)}
          aria-label={`Source ${number}: ${label(source)}`}
          className="mx-0.5 min-w-5 rounded-sm bg-mark px-1 text-[0.78em] leading-5 font-semibold text-on-mark tabular-nums hover:brightness-95"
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
  return (
    <div>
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
        <ul aria-label="Sources" className="mt-4 flex flex-wrap gap-2">
          {cited.map((source) => (
            <li key={source.index} className="max-w-full">
              <button
                type="button"
                onClick={() => show(source)}
                className="flex max-w-full items-center gap-2 rounded-md border border-line bg-surface py-1 pr-2.5 pl-1 text-sm hover:border-muted"
              >
                <span className="min-w-5 rounded-sm bg-mark px-1 text-xs leading-5 font-semibold text-on-mark tabular-nums">
                  {source.index}
                </span>
                <span className="truncate">{source.document_name}</span>
                {source.query && <span className="shrink-0 text-muted">calculated</span>}
                {source.page && <span className="shrink-0 text-muted">p. {source.page}</span>}
              </button>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
});

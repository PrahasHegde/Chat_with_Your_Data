import { Download, FileDown, FileText, RotateCw, Table } from "lucide-react";
import { useRef } from "react";
import { api } from "@/api/client";
import type { Message } from "@/api/types";
import { downloadCsv, printPart } from "@/components/download";
import { Menu, menuItem } from "@/components/Menu";
import { toCsv } from "@/features/data/format";
import { Answer } from "./Answer";
import { AnswerCard, actionButton, CopyButton } from "./AnswerCard";
import { citedSources, groupByDocument } from "./citations";
import { QUESTION } from "./useStickToBottom";

interface Props {
  conversationId: string;
  message: Message;
  /** What was asked, used as the title of downloads. */
  question: string;
  onRegenerate?: () => void;
}

export function MessageRow({ conversationId, message, question, onRegenerate }: Props) {
  const card = useRef<HTMLElement>(null);
  const { id, role, content, sources } = message;

  if (role === "user") {
    return (
      <div
        {...{ [QUESTION]: true }}
        className="ml-auto w-fit max-w-[85%] rounded-2xl rounded-br-md bg-raised px-4 py-2.5 wrap-anywhere whitespace-pre-wrap"
      >
        {content}
      </div>
    );
  }

  const documents = new Set(
    groupByDocument(citedSources(content, sources)).map((group) => group[0]!.document_id),
  ).size;
  const figures = sources.find((source) => source.query)?.query;

  return (
    <AnswerCard
      ref={card}
      note={documents > 0 ? `from ${documents} ${documents === 1 ? "document" : "documents"}` : ""}
      actions={
        <>
          <CopyButton markdown={content} card={card} />
          <Menu
            label="Download this answer"
            triggerClass={actionButton}
            trigger={
              <>
                <Download size={16} aria-hidden /> Download
              </>
            }
          >
            <button
              type="button"
              onClick={() => card.current && printPart(question, card.current)}
              className={menuItem}
            >
              <FileDown size={16} aria-hidden /> PDF
            </button>
            {/* An answer that was stopped has no saved id until the chat is loaded again. */}
            {id > 0 && (
              <>
                <a href={api.exportUrl(conversationId, "docx", id)} download className={menuItem}>
                  <FileText size={16} aria-hidden /> Word document
                </a>
                <a href={api.exportUrl(conversationId, "md", id)} download className={menuItem}>
                  <FileText size={16} aria-hidden /> Markdown
                </a>
              </>
            )}
            {figures && (
              <button
                type="button"
                onClick={() => downloadCsv("figures.csv", toCsv(figures.columns, figures.rows))}
                className={menuItem}
              >
                <Table size={16} aria-hidden /> Figures for Excel (CSV)
              </button>
            )}
          </Menu>
          {onRegenerate && (
            <button type="button" onClick={onRegenerate} className={`${actionButton} ml-auto`}>
              <RotateCw size={16} aria-hidden /> Answer again
            </button>
          )}
        </>
      }
    >
      <Answer content={content} sources={sources} />
    </AnswerCard>
  );
}

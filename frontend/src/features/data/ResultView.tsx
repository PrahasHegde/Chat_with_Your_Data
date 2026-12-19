import { Download } from "lucide-react";
import type { QueryResult } from "@/api/types";
import { downloadCsv } from "@/components/download";
import { DataTable } from "./DataTable";
import { toCsv } from "./format";

/** Everything behind a calculation: all rows, and the SQL to check it by. */
export function ResultView({ result }: { result: QueryResult }) {
  const { columns, rows, sql, truncated } = result;

  const download = () => downloadCsv("figures.csv", toCsv(columns, rows));

  return (
    <div className="flex min-h-0 flex-1 flex-col">
      <div className="flex items-center justify-between gap-3 py-2 pr-3 pl-5 text-sm">
        <span className="text-muted">
          {truncated && "First "}
          {rows.length.toLocaleString()} {rows.length === 1 ? "row" : "rows"}
        </span>
        <button
          type="button"
          onClick={download}
          className="flex items-center gap-1.5 rounded-md px-2 py-1 font-medium text-primary hover:bg-raised"
        >
          <Download size={15} aria-hidden /> Download CSV
        </button>
      </div>
      <div className="min-h-0 overflow-auto border-y border-line px-2" tabIndex={0}>
        <DataTable columns={columns} rows={rows} />
      </div>
      <details open className="max-h-[40%] shrink-0 overflow-y-auto px-5 py-3 text-sm">
        <summary className="font-medium">How this was calculated</summary>
        <pre className="mt-2 rounded-lg bg-raised p-3 text-xs leading-relaxed whitespace-pre-wrap">
          {sql}
        </pre>
      </details>
    </div>
  );
}

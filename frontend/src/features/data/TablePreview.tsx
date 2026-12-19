import { useState } from "react";
import { useTables } from "@/api/queries";
import { DataTable } from "./DataTable";

/** The first rows of a spreadsheet, with a tab for each sheet. */
export function TablePreview({ documentId }: { documentId: string }) {
  const { data: tables, error } = useTables(documentId);
  const [selected, setSelected] = useState(0);
  if (error) return <p className="p-5 text-sm text-danger">{error.message}</p>;
  const table = tables?.[selected];
  if (!table) return null;

  return (
    <div className="flex min-h-0 flex-1 flex-col border-t border-line">
      <div className="flex items-center gap-1 overflow-x-auto px-3 py-2 text-sm">
        {tables.length > 1 &&
          tables.map(({ name }, i) => (
            <button
              key={name}
              type="button"
              aria-pressed={i === selected}
              onClick={() => setSelected(i)}
              className={`rounded-md px-2 py-1 whitespace-nowrap ${i === selected ? "bg-raised font-medium" : "text-muted hover:text-ink"}`}
            >
              {name}
            </button>
          ))}
        <span className="ml-auto px-2 py-1 whitespace-nowrap text-muted">
          {table.rows.length < table.row_count && `First ${table.rows.length} of `}
          {table.row_count.toLocaleString()} {table.row_count === 1 ? "row" : "rows"}
        </span>
      </div>
      <div className="min-h-0 flex-1 overflow-auto border-t border-line px-2" tabIndex={0}>
        <DataTable columns={table.columns} rows={table.rows} />
      </div>
    </div>
  );
}

import type { Column } from "@/api/types";
import { type Cell, formatCell } from "./format";

const ALIGNMENT = {
  number: "text-right tabular-nums",
  date: "whitespace-nowrap tabular-nums",
  text: "min-w-24",
};

export function DataTable({ columns, rows }: { columns: Column[]; rows: Cell[][] }) {
  return (
    <table className="text-sm">
      <thead>
        <tr>
          {columns.map(({ name, type }) => (
            <th
              key={name}
              scope="col"
              className={`sticky top-0 border-b border-line bg-surface px-3 py-2 font-semibold whitespace-nowrap ${type === "number" ? "text-right" : "text-left"}`}
            >
              {name}
            </th>
          ))}
        </tr>
      </thead>
      <tbody>
        {rows.map((row, i) => (
          // Rows never move, and query results have no natural key.
          <tr key={i} className="border-b border-line last:border-0">
            {columns.map((column, j) => (
              <td
                key={column.name}
                className={`px-3 py-1.5 align-top ${ALIGNMENT[column.type]}`}
              >
                {formatCell(row[j] ?? null, column)}
              </td>
            ))}
          </tr>
        ))}
      </tbody>
    </table>
  );
}

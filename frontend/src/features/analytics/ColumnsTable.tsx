import type { Analysis, ColumnProfile } from "@/api/types";
import { formatCell } from "@/features/data/format";

const KINDS = { number: "Number", date: "Date", text: "Text" };

function range(column: ColumnProfile) {
  if (column.lowest === null || column.type === "text") return "";
  if (column.lowest === column.highest) return formatCell(column.lowest, column);
  return `${formatCell(column.lowest, column)} to ${formatCell(column.highest, column)}`;
}

/** What each column holds and how complete it is, to judge how far to trust the figures. */
export function ColumnsTable({ data }: { data: Analysis }) {
  const { columns, total_rows, duplicates } = data;
  const gaps = columns.filter((c) => c.missing > 0).length;
  const summary = [
    gaps === 0
      ? "No empty cells"
      : `${gaps} ${gaps === 1 ? "column has" : "columns have"} empty cells`,
    duplicates === 0
      ? "no duplicate rows"
      : `${duplicates.toLocaleString()} duplicate ${duplicates === 1 ? "row" : "rows"}`,
  ].join(", ");

  return (
    <section className="rounded-2xl border border-line bg-surface">
      <div className="px-4 pt-4 sm:px-5">
        <h2 className="font-medium">Columns and data quality</h2>
        <p className="text-sm text-muted">{summary}, in the whole table</p>
      </div>
      <div className="mt-2 overflow-x-auto px-2 pb-2" tabIndex={0}>
        <table className="w-full text-sm">
          <thead>
            <tr className="border-b border-line text-left">
              {["Column", "Type", "Empty", "Different values", "Range"].map((name) => (
                <th
                  key={name}
                  scope="col"
                  className="px-2 py-2 font-semibold whitespace-nowrap sm:px-3"
                >
                  {name}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {columns.map((column) => (
              <tr key={column.name} className="border-b border-line last:border-0">
                <td className="px-2 py-2 font-medium sm:px-3">{column.name}</td>
                <td className="px-2 py-2 text-muted sm:px-3">{KINDS[column.type]}</td>
                <td className="px-2 py-2 whitespace-nowrap tabular-nums sm:px-3">
                  {column.missing === 0
                    ? "None"
                    : `${column.missing.toLocaleString()} (${((column.missing / total_rows) * 100).toFixed(1)}%)`}
                </td>
                <td className="px-2 py-2 tabular-nums sm:px-3">
                  {column.distinct.toLocaleString()}
                </td>
                <td className="max-w-80 truncate px-2 py-2 text-muted sm:px-3">{range(column)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}

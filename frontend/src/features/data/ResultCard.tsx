import { useMemo, useState } from "react";
import type { QueryResult } from "@/api/types";
import { Select } from "@/components/Select";
import { BarChart } from "./BarChart";
import { chooseChart, points } from "./chart";
import { DataTable } from "./DataTable";
import { formatCell } from "./format";
import { LineChart } from "./LineChart";

const TABLE_ROWS = 8;

/** A calculation shown under an answer: a chart when its shape suits one, otherwise a table. */
export function ResultCard({ result, onOpen }: { result: QueryResult; onOpen: () => void }) {
  const chart = useMemo(() => chooseChart(result), [result]);
  const [chosen, setChosen] = useState<number | null>(null);
  const { columns, rows } = result;

  // The answer itself already states a single figure.
  if (rows.length === 0 || (rows.length === 1 && columns.length === 1)) return null;

  let body = <DataTable columns={columns} rows={rows.slice(0, TABLE_ROWS)} />;
  if (chart) {
    const measure = chosen ?? chart.measures[0]!;
    const column = columns[measure]!;
    const Chart = chart.kind === "line" ? LineChart : BarChart;
    const title = `${column.name} by ${columns[0]!.name}`;
    body = (
      <figure className="p-4">
        <figcaption className="mb-4 flex items-center justify-between gap-3 text-sm font-medium">
          {title}
          {chart.measures.length > 1 && (
            <span className="print:hidden">
              <Select
                aria-label="Figure to show"
                value={measure}
                onChange={(event) => setChosen(Number(event.target.value))}
                className="max-w-40 rounded-md border border-line bg-surface py-1 pl-2 font-normal"
              >
                {chart.measures.map((i) => (
                  <option key={i} value={i}>
                    {columns[i]!.name}
                  </option>
                ))}
              </Select>
            </span>
          )}
        </figcaption>
        <Chart
          points={points(result, chart.kind, measure)}
          format={(value) => formatCell(value, column)}
          label={title}
        />
      </figure>
    );
  }

  return (
    <div className="mt-5 break-inside-avoid overflow-hidden rounded-xl border border-line bg-surface">
      <div className="overflow-x-auto">{body}</div>
      <button
        type="button"
        onClick={onOpen}
        className="w-full border-t border-line px-4 py-2 text-left text-sm text-muted hover:bg-raised hover:text-ink print:hidden"
      >
        {rows.length > TABLE_ROWS && !chart
          ? `Show ${rows.length} rows and the calculation`
          : "Show the figures and the calculation"}
      </button>
    </div>
  );
}

import type { QueryResult } from "@/api/types";

const MAX_BARS = 20;
const MIN_LINE_POINTS = 3;
const ISO_DATE = /^\d{4}-\d{2}(-\d{2})?([ T]|$)/;
const TIME_NAME = /year|quarter|month|week|day/i;

export interface Point {
  label: string;
  /** Position along a time axis; unused by bars. */
  x: number;
  value: number;
}

export interface ChartSpec {
  kind: "bar" | "line";
  /** Indexes of the numeric columns that can be plotted, one at a time. */
  measures: number[];
}

/**
 * Decide whether a result is worth drawing: one labelling column, then figures. Anything else,
 * such as a single number or a list of records, reads better as text or a table.
 */
export function chooseChart({ columns, rows, truncated }: QueryResult): ChartSpec | null {
  const [label, ...rest] = columns;
  if (!label || truncated || rows.length < 2) return null;
  // A second text column means a label alone does not identify a row.
  if (rest.length === 0 || rest.some((column) => column.type !== "number")) return null;

  const labels = rows.map((row) => row[0] ?? null);
  if (new Set(labels).size !== labels.length || labels.includes(null)) return null;

  const measures = rest
    .map((_, i) => i + 1)
    .filter((i) => rows.filter((row) => typeof row[i] === "number").length > 1);
  if (measures.length === 0) return null;

  const isTime =
    label.type === "number"
      ? TIME_NAME.test(label.name)
      : labels.every((value) => ISO_DATE.test(String(value)));
  if (isTime && rows.length >= MIN_LINE_POINTS) return { kind: "line", measures };
  if (label.type === "number" && !isTime) return null;
  return rows.length <= MAX_BARS ? { kind: "bar", measures } : null;
}

export function points({ rows }: QueryResult, kind: ChartSpec["kind"], measure: number): Point[] {
  const all = rows.flatMap((row) => {
    const label = row[0];
    const value = row[measure];
    if (typeof value !== "number") return [];
    const x = typeof label === "number" ? label : Date.parse(String(label));
    return [{ label: String(label), x, value }];
  });
  return kind === "line" ? all.sort((a, b) => a.x - b.x) : all;
}

/** Round axis values covering the data, about `count` of them. */
export function ticks(low: number, high: number, count = 4): number[] {
  if (low === high) [low, high] = [Math.min(low, 0), Math.max(high, 0) || 1];
  const rough = (high - low) / count;
  const magnitude = 10 ** Math.floor(Math.log10(rough));
  const step = [1, 2, 5, 10].find((m) => m * magnitude >= rough * 0.999)! * magnitude;
  const first = Math.floor(low / step + 1e-9);
  const last = Math.ceil(high / step - 1e-9);
  // Multiplying whole numbers, then trimming, avoids values like 0.30000000000000004.
  return Array.from({ length: last - first + 1 }, (_, i) =>
    Number(((first + i) * step).toPrecision(12)),
  );
}

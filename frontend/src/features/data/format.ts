import type { Column } from "@/api/types";

export type Cell = string | number | boolean | null;

// Digits that name something rather than count it, so "2,024" never appears as a year.
const LABEL_LIKE = /(^|[\s_])(id|code|year|zip|postcode|month|week|day)([\s_]|$)/i;

export const isSpreadsheet = (extension: string) => extension === ".csv" || extension === ".xlsx";

export function formatCell(value: Cell, column: Column): string {
  if (value === null) return "";
  if (typeof value !== "number" || LABEL_LIKE.test(column.name)) return String(value);
  if (Number.isInteger(value)) return value.toLocaleString();
  // Two decimals line up in a column, but would round small ratios away to nothing.
  return value.toLocaleString(
    undefined,
    Math.abs(value) < 1
      ? { maximumSignificantDigits: 3 }
      : { minimumFractionDigits: 2, maximumFractionDigits: 2 },
  );
}

/** Axis numbers: in full below 10,000 and compact (12K) on an axis that goes beyond. */
export function axisFormat(largest: number) {
  const format = new Intl.NumberFormat(
    undefined,
    largest >= 10_000
      ? { notation: "compact", maximumFractionDigits: 1 }
      : { maximumFractionDigits: 2 },
  );
  return (value: number) => format.format(value);
}

export function toCsv(columns: Column[], rows: Cell[][]): string {
  const quote = (value: Cell) => {
    const text = value === null ? "" : String(value);
    return /[",\r\n]/.test(text) ? `"${text.replaceAll('"', '""')}"` : text;
  };
  return [columns.map((c) => c.name), ...rows].map((row) => row.map(quote).join(",")).join("\r\n");
}

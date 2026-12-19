import { describe, expect, it } from "vitest";
import type { Column, QueryResult } from "@/api/types";
import { chooseChart, points, ticks } from "./chart";
import { formatCell, toCsv } from "./format";

const column = (name: string, type: Column["type"]): Column => ({ name, type });
const result = (columns: Column[], rows: QueryResult["rows"]): QueryResult => ({
  sql: "",
  columns,
  rows,
  truncated: false,
});
const region = column("Region", "text");
const total = column("Total", "number");

describe("chooseChart", () => {
  it("draws categories as bars and time as a line", () => {
    const regions = result([region, total], [["N", 1], ["S", 2], ["E", 3]]);
    expect(chooseChart(regions)).toEqual({ kind: "bar", measures: [1] });

    const months = result(
      [column("Month", "text"), total],
      [["2024-03", 3], ["2024-01", 1], ["2024-02", 2]],
    );
    expect(chooseChart(months)?.kind).toBe("line");
    expect(points(months, "line", 1).map((p) => p.value)).toEqual([1, 2, 3]);

    const years = result([column("Year", "number"), total], [[2022, 1], [2023, 2], [2024, 3]]);
    expect(chooseChart(years)?.kind).toBe("line");
  });

  it("leaves everything else to text or a table", () => {
    const refuse = (columns: Column[], rows: QueryResult["rows"]) =>
      expect(chooseChart(result(columns, rows))).toBeNull();
    refuse([total], [[60]]);
    refuse([region, total], [["N", 1]]);
    refuse([region, column("Product", "text"), total], [["N", "a", 1], ["S", "b", 2]]);
    refuse([region, total], [["N", 1], ["N", 2]]);
    refuse([column("Store id", "number"), total], [[1, 5], [2, 6]]);
    refuse([region, total], Array.from({ length: 21 }, (_, i) => [`r${i}`, i]));
  });
});

it("picks round ticks that cover the data", () => {
  expect(ticks(0, 93)).toEqual([0, 50, 100]);
  expect(ticks(-12, 30)).toEqual([-20, 0, 20, 40]);
  expect(ticks(0, 0.4)).toEqual([0, 0.1, 0.2, 0.3, 0.4]);
  expect(ticks(5, 5)[0]).toBe(0);
});

it("formats years plainly and escapes CSV", () => {
  expect(formatCell(2024, column("Year", "number"))).toBe("2024");
  expect(formatCell(1234, total)).toBe((1234).toLocaleString());
  expect(toCsv([region], [['a "b", c'], [null]])).toBe('Region\r\n"a ""b"", c"\r\n');
});

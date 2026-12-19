import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import Markdown from "react-markdown";
import { describe, expect, it } from "vitest";
import type { Source } from "@/api/types";
import { citationNumber, citedSources, groupByDocument, remarkCitations } from "./citations";

const source = (index: number): Source => ({
  index,
  document_id: "d",
  document_name: "a.pdf",
  page: index,
  text: "",
});

const render = (children: string) =>
  renderToStaticMarkup(
    createElement(Markdown, { children, remarkPlugins: [[remarkCitations, { count: 3 }]] }),
  );

describe("citations", () => {
  it("links every marker style", () => {
    expect(render("A [1][2], B [1, 3], C 【2†source】.")).toBe(
      '<p>A <a href="#source-1">1</a><a href="#source-2">2</a>, B <a href="#source-1">1</a>' +
        '<a href="#source-3">3</a>, C <a href="#source-2">2</a>.</p>',
    );
  });

  it("links inside nested formatting", () => {
    expect(render("- **bold [1]**")).toContain('<strong>bold <a href="#source-1">1</a></strong>');
  });

  it("leaves code and numbers without a source alone", () => {
    expect(render("`x[1]` in [2024]")).toBe("<p><code>x[1]</code> in [2024]</p>");
  });

  it("lists cited sources once, in order of mention", () => {
    const sources = [source(1), source(2), source(3)];
    expect(citedSources("x [3] y [1][3] z [9]", sources).map((s) => s.index)).toEqual([3, 1]);
  });

  it("reads numbers only from citation links", () => {
    expect(citationNumber("#source-12")).toBe(12);
    expect(citationNumber("https://example.com")).toBeNull();
  });
});

it("groups sources by document, keeping calculations apart", () => {
  const from = (index: number, document_id: string, query?: unknown) =>
    ({ index, document_id, query }) as Source;
  const groups = groupByDocument([from(3, "a"), from(2, "b"), from(1, "a"), from(4, "a", {})]);
  expect(groups.map((group) => group.map((s) => s.index))).toEqual([[1, 3], [2], [4]]);
});

import type { Nodes, PhrasingContent, RootContent, Text } from "mdast";
import type { Source } from "@/api/types";

// [1], [1, 2] and the 【1】 or 【1†source】 form that some models prefer.
const CITATION = /\[(\d+(?:\s*,\s*\d+)*)\]|【\s*(\d+)[^】]*】/g;
const PREFIX = "#source-";

const numbersIn = (match: RegExpMatchArray) => (match[1] ?? match[2] ?? "").split(",").map(Number);

/** The sources an answer actually cites, in order of first mention. */
export function citedSources(content: string, sources: Source[]): Source[] {
  const numbers = new Set([...content.matchAll(CITATION)].flatMap(numbersIn));
  return [...numbers].flatMap((n) => sources.find((source) => source.index === n) ?? []);
}

/** Sources from the same document together, with calculations apart from passages. */
export function groupByDocument(sources: Source[]): Source[][] {
  const groups = new Map<string, Source[]>();
  for (const source of [...sources].sort((a, b) => a.index - b.index)) {
    const key = `${source.document_id} ${source.query ? "calculated" : ""}`;
    groups.set(key, [...(groups.get(key) ?? []), source]);
  }
  return [...groups.values()];
}

/** Read the source number back out of a link made by `remarkCitations`. */
export const citationNumber = (href: string | undefined) =>
  href?.startsWith(PREFIX) ? Number(href.slice(PREFIX.length)) : null;

/**
 * Remark plugin turning citation markers into links. Working on text nodes leaves code alone, and
 * numbers without a matching source (such as a year in brackets) stay as plain text.
 */
export function remarkCitations({ count }: { count: number }) {
  const split = ({ value }: Text): PhrasingContent[] => {
    const parts: PhrasingContent[] = [];
    let end = 0;
    for (const match of value.matchAll(CITATION)) {
      const numbers = numbersIn(match);
      if (numbers.some((n) => n < 1 || n > count)) continue;
      if (match.index > end) parts.push({ type: "text", value: value.slice(end, match.index) });
      for (const n of numbers) {
        parts.push({
          type: "link",
          url: `${PREFIX}${n}`,
          children: [{ type: "text", value: `${n}` }],
        });
      }
      end = match.index + match[0].length;
    }
    if (end < value.length) parts.push({ type: "text", value: value.slice(end) });
    return parts;
  };

  const walk = (node: Nodes) => {
    if (!("children" in node) || node.type === "link") return;
    const children: RootContent[] = node.children;
    node.children = children.flatMap<RootContent>((child) => {
      if (child.type === "text") return split(child);
      walk(child);
      return child;
    }) as typeof node.children;
  };
  return walk;
}

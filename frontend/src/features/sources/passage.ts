/**
 * A passage without what only gets in the way of reading it: Markdown symbols, and the outer levels
 * of a heading such as "Handbook › Leave › Parental leave".
 */
export const plainPassage = (text: string) =>
  text
    .replace(/(\*\*|__)(\S(?:.*?\S)?)\1/g, "$2")
    .replace(/^#{1,6}\s+/gm, "")
    .replace(/^.{1,200} › (.+)$/gm, "$1");

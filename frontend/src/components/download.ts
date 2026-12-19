/** Offer text made in the browser as a file. */
export function downloadText(name: string, text: string, type: string) {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([text], { type }));
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}

// The byte order mark makes Excel read the file as UTF-8.
export const downloadCsv = (name: string, csv: string) =>
  downloadText(name, `\ufeff${csv}`, "text/csv");

/**
 * Print a copy of one part of the page, which is how browsers save to PDF. Printing needs no font
 * or layout code of our own, so every language and chart comes out as it looks on the screen.
 */
export function printPart(title: string, part: HTMLElement) {
  let sheet = document.getElementById("print");
  if (!sheet) {
    sheet = document.createElement("div");
    sheet.id = "print";
    document.body.append(sheet);
  }
  const heading = document.createElement("h1");
  heading.textContent = title;
  // Left in place afterwards: phones return from print() before they have copied the page.
  sheet.replaceChildren(heading, part.cloneNode(true));

  const before = document.title;
  document.title = title; // suggested as the file name
  window.addEventListener("afterprint", () => (document.title = before), { once: true });
  window.print();
}

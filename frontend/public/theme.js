// Applies the theme before first paint so the page does not flash. A separate file, because the
// content security policy blocks inline scripts.
const saved = localStorage.getItem("theme");
const dark = matchMedia("(prefers-color-scheme: dark)").matches;
document.documentElement.dataset.theme = saved ?? (dark ? "dark" : "light");

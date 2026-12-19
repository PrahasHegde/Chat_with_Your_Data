/** Whether the main way to point is a finger, as on phones and tablets. */
export const isTouch = window.matchMedia("(pointer: coarse)").matches;

/**
 * Keep the app within the part of the screen that an on-screen keyboard leaves free. Some browsers
 * lay the keyboard over the page instead of making the page smaller.
 */
export function fitAboveKeyboard() {
  const view = window.visualViewport;
  if (!view) return;
  const fit = () => {
    const style = document.documentElement.style;
    const covered = window.innerHeight - view.height;
    // Zooming in also shrinks the visible part, and must not change the layout.
    if (view.scale > 1.01 || covered < 100) {
      style.removeProperty("--app-height");
      return;
    }
    style.setProperty("--app-height", `${view.height}px`);
    window.scrollTo(0, 0);
  };
  view.addEventListener("resize", fit);
  view.addEventListener("scroll", fit);
}

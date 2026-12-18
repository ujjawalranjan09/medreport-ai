/**
 * Top-layer dialog exit fallback & scroll-reveal fallback helpers.
 * Mirrors the Modern Web Guidance patterns for `animate-to-from-top-layer`
 * and `scroll-entry-exit-effects`.
 */

let supportsDisplayTransition: boolean | undefined;

export function canTransitionDisplay(): boolean {
  if (supportsDisplayTransition !== undefined) return supportsDisplayTransition;
  if (
    typeof window === 'undefined' ||
    !window.CSS?.supports?.('transition-behavior', 'allow-discrete') ||
    !document.body
  ) {
    return false;
  }
  const probe = document.createElement('div');
  probe.style.cssText = 'transition: display 1s allow-discrete !important; display: block;';
  document.body.appendChild(probe);
  getComputedStyle(probe).display;
  probe.style.display = 'none';
  supportsDisplayTransition = getComputedStyle(probe).display === 'block';
  probe.remove();
  return supportsDisplayTransition;
}

export function supportsTopLayerExit(): boolean {
  return (
    typeof window !== 'undefined' &&
    Boolean(window.CSS?.supports?.('overlay', 'auto')) &&
    canTransitionDisplay()
  );
}

/**
 * Closes a `<dialog>` smoothly: uses native `overlay` + `allow-discrete` when
 * supported, or sets `data-closing` and waits for running animations in
 * Firefox / Safari before calling `.close()`.
 */
export async function closeTopLayer(
  dialog: HTMLDialogElement | null,
  onClosed?: () => void,
): Promise<void> {
  if (!dialog) {
    onClosed?.();
    return;
  }

  if (!dialog.open) {
    onClosed?.();
    return;
  }

  if (!supportsTopLayerExit()) {
    dialog.setAttribute('data-closing', '');
    const animations = dialog.getAnimations({ subtree: true });
    if (animations.length > 0) {
      await Promise.race([
        Promise.allSettled(animations.map((a) => a.finished)),
        new Promise<void>((resolve) => setTimeout(resolve, 400)),
      ]);
    }
    if (!dialog.hasAttribute('data-closing')) return;
    dialog.removeAttribute('data-closing');
  }

  dialog.close();
  onClosed?.();
}

/**
 * Progressive-enhancement fallback for `.mr-reveal` elements when CSS
 * `animation-timeline: view()` + `animation-range: entry` is unavailable.
 */
export function observeScrollReveals(root: ParentNode = document): () => void {
  if (typeof window === 'undefined') return () => {};
  const supportsViewTimeline =
    window.CSS?.supports?.('(animation-timeline: view()) and (animation-range: entry)') ?? false;
  const prefersMotion = window.matchMedia('(prefers-reduced-motion: no-preference)').matches;

  if (supportsViewTimeline || !prefersMotion) {
    return () => {};
  }

  const targets = Array.from(root.querySelectorAll<HTMLElement>('.mr-reveal'));
  if (targets.length === 0) return () => {};

  const observer = new IntersectionObserver(
    (entries) => {
      for (const entry of entries) {
        if (entry.isIntersecting) {
          entry.target.classList.add('is-revealed');
          observer.unobserve(entry.target);
        }
      }
    },
    { threshold: 0.12, rootMargin: '0px 0px -40px 0px' },
  );

  for (const el of targets) {
    el.classList.add('mr-reveal-fallback');
    observer.observe(el);
  }

  return () => observer.disconnect();
}

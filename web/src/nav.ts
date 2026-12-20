// The URL hash follows what is on screen, so every view has a link and the
// browser's back/forward buttons move between views:
//   (none)              start menu (or the menu over a running game)
//   #play  #watch       a live game with you in it / bots only
//   #replay  #report    a replay / the report of the current game
//   #train  #mine       training lab tabs
//   #compare=a,b        Compare tab with exactly those strategies picked
//   #s=…                a shared strategy (offered in My strategies)
// Views call setRoute when they open; main applies a route when the hash
// changes from outside (back/forward, a pasted link, on load).

let current = decodeURIComponent(location.hash.slice(1));
/** While a route from the URL is being applied, views only normalize it (no new history entry). */
let applying = 0;

export function route(): string {
  return current;
}

/** The view now on screen is `r`. Pushes a history entry unless `replace` (or a route is being applied). */
export function setRoute(r: string, replace = false): void {
  if (r === current) return;
  current = r;
  const url = location.pathname + location.search + (r ? `#${r}` : '');
  if (replace || applying) history.replaceState(null, '', url);
  else history.pushState(null, '', url);
}

/** Run `f` (which opens the view for the URL's route) without adding history entries. */
export function withoutHistory(f: () => void): void {
  applying++;
  try { f(); } finally { applying--; }
}

/** Calls `f` with the new route whenever the URL changes from outside. */
export function onRouteChange(f: (r: string) => void): void {
  const go = () => {
    const r = decodeURIComponent(location.hash.slice(1));
    if (r === current) return;
    current = r;
    withoutHistory(() => f(r));
  };
  addEventListener('popstate', go);
  addEventListener('hashchange', go);
}

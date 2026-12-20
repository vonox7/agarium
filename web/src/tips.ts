// Hover explanations. Short labels on screen, plain-language meaning on hover.
//  - HTML: any element with a data-tip attribute.
//  - Canvas: drawing code registers hit boxes with addTip(); the owner of
//    the canvas calls tipAt() on mousemove.

// Tooltip markup (kept tiny on purpose):
//   line breaks      "\n" (in HTML attributes: &#10;)
//   **bold**
//   {food} {prey} …  the word in its colour (see COLORS), bold
//   {+} {-}          a cyan "+" / orange "−"
//   `W`              a key cap

const COLORS: Record<string, string> = {
  food: '#96c8ff', prey: '#ffd24f', danger: '#ff5e7a', threat: '#ff5e7a',
  virus: '#55e37a', obstacle: '#55e37a', wall: '#8f7bff', hide: '#4fd1ff', decision: '#ffffff',
  hunter: '#f0525c', farmer: '#f08a34', coward: '#3e9cf0', pursuit: '#56cadd', tracker: '#c9925a', neural: '#a66cf5', radar: '#e8559e', sidestep: '#ffa94d',
  field: '#2fbfae', random: '#8e97ab', human: '#ffc83d', safe: '#9fb0d8', threatened: '#ff6b81',
};

// Two different things:
//  * an ALGORITHM is the code that decides (field, tracker, neural, radar, random);
//  * a STRATEGY is one set of weights for an algorithm. The field algorithm has
//    three hand-made strategies (hunter, farmer, coward); the nets come with
//    default weights, and evolution or {gene=…} overrides make new strategies.

const ALGORITHM: Record<string, string> = {
  human: '{human}\nYou, steering with the mouse.',
  field: 'Adds up weighted pulls ({food}, {prey}, {danger}, {wall}…) and moves along the sum.\nStrategies = different weights: {hunter}, {farmer}, {coward}.',
  pursuit: 'Checks **16 directions** for food and compares arrival times with nearby threats. It favors routes where it can get there first and risks less of its mass.',
  tracker: 'The {hunter}’s steering field, plus **motion**: it remembers where every cell was at its last look, so it knows how they move.\nIt judges threats and prey **where they will be** (`lookahead`), fears a threat more while it comes closer and less while it moves away (`approach`), and splits where the prey is going.\nWith both genes at 0 it plays exactly like the hunter.',
  neural: 'A tiny neural net that decides **how much each pull counts**: {food}, {danger}, {prey}, {virus}, {wall}, {hide}, {sidestep} (across the danger, toward open space).\nIt reads only facts that don’t depend on direction (how strong each pull is, how they line up, whether a threat or prey is in split reach, whether a split would land), so it behaves the same whichever way it faces: **17 inputs → 6 → 7 gains + split**. A split always goes for the best prey.',
  radar: 'A neural net that sees the screen as **8 directions × 4 senses**: {food}, {threat}, {prey}, {obstacle}.\nOne small net scores **each direction** from what is ahead, beside and behind it; the bot goes the way of the best scores. It splits when a split would land, at the best prey.',
  random: 'Baseline: moves and splits **at random**.\nThe floor every strategy should beat.',
};

const FIELD_STRATEGY: Record<string, string> = {
  hunter: 'Chases smaller cells and **splits onto them**.',
  farmer: 'Mostly **eats food**, avoids fights, plays safe.',
  coward: 'Keeps **far away** from anything bigger and hides under viruses.',
};

/** Which algorithm a strategy name belongs to, when only the name is known. */
export function algorithmOf(strategy: string, kind?: string): string {
  if (kind) return kind;
  if (FIELD_STRATEGY[strategy]) return 'field';
  return strategy.replace(/[{@-].*$/, '');
}

/** "field · hunter", or just "radar" when the bot runs the algorithm's default weights. */
export function botType(strategy: string, kind?: string): string {
  const algo = algorithmOf(strategy, kind);
  return strategy === algo ? algo : `${algo} · ${strategy}`;
}

/** Hover text for a bot: its strategy, then the algorithm behind it. */
export function strategyTip(strategy: string, kind?: string): string {
  const algo = algorithmOf(strategy, kind);
  if (algo === 'human') return ALGORITHM.human;
  const algoLine = `**Algorithm:** {${algo}}\n${ALGORITHM[algo] ?? ''}`;
  if (strategy === algo) return `**Strategy:** built-in weights\n${algoLine}`;
  const base = strategy.endsWith('-base') ? strategy.slice(0, -5) : '';
  const own = FIELD_STRATEGY[strategy] ?? (base ? `The hand-made original of {${base}}, before training.\n{${base}} now runs a genome tuned in the Strategy lab; this one keeps playing for comparison.` : 'Custom weights (gene overrides or evolved).');
  return `**Strategy:** {${strategy}}\n${own}\n\n${algoLine}`;
}

/** Hover text for an algorithm alone. */
export function algorithmTip(algo: string): string {
  return `**Algorithm:** {${algo}}\n${ALGORITHM[algo] ?? ''}`;
}

const AXIS = '\n**x:** {-} left · {+} right\n**y:** {-} up · {+} down';

const TERMS: Record<string, string> = {
  // steering terms / net inputs (vector senses)
  food: '{food}\nDirection with the most food nearby.\nLonger = more food.',
  prey: '{prey}\nPull toward **smaller** cells I can eat.\nLonger = juicier or closer.',
  danger: '{danger}\nPush **away** from bigger cells that could eat me.\nGrows fast when they get close.',
  virus: '{virus}\nPush away from viruses that would **pop** my biggest cell.',
  wall: '{wall}\nPush away from map edges **on screen**.',
  hide: '{hide}\nPull toward a virus big enough to **hide under**.\nSmall cells are safe there.',
  // radar channels
  threat: '{threat}\nHow close and how big the most dangerous cell in that direction is.',
  obstacle: '{obstacle}\nViruses that would pop me, and map edges on screen, in that direction.',
  // globals / scalars
  size: '**size**\nMy total mass, log scale.\n0 = start size · 1 ≈ 10 000 mass',
  'split shot': '**split shot**\n1 when splitting **right now** would land on a prey cell.',
  'prey near': '**prey near**\nHow strong the {prey} pull is: 0 = nothing to eat · 1 = big prey close by.\nWhether a split would land is for the net to learn.',
  cells: '**cells**\nHow split I am: pieces ÷ 16.',
  'merge ready': '**merge ready**\nHow soon my pieces can merge again.\n0 = just split · 1 = can merge (or not split)',
  // outputs
  'move x': '**move x** · output\nWhere to steer: {-} left · {+} right',
  'move y': '**move y** · output\nWhere to steer: {-} up · {+} down',
  split: '**split** · output\nAbove 0 = split now, toward where it moves.',
  // states & overlays
  safe: '{safe}\nNothing on screen can eat this cell right now.',
  threatened: '{threatened}\nA bigger cell nearby could eat this cell.',
  'split attack!': '**Split attack!**\nSplitting to catch a smaller cell.',
  walls: '**walls**\nHow many of the 4 map edges are on this bot\'s screen.\nBots only know walls they can see.',
  merge: '**merge**\nHow soon this bot’s pieces can merge.\n0 = just split · 1 = ready',
  'radar hidden': '**Glyph:** how active it is for each of the 8 directions\n(wedge = direction; right = right on screen).\n{+} cyan = active · {-} orange = negative\nThe same neuron, with the same weights, judges every direction.',
  'direction score': '**Direction scores**\nEach wedge = one direction; brighter = larger share.\nThe bot heads for the share-weighted blend of the directions ({decision} arrow).',
  hidden: '**Hidden neuron**\n**Glyph:** its weights, laid out like the radar.\nRings inside → out: {food} · {threat} · {prey} · {obstacle}\nWedges = 8 directions (right = right on screen).\n{+} cyan = pushes it up · {-} orange = pushes it down\n**Outer ring:** how active it is now.',
  'radar view': '**What it senses now**\n8 directions × 4 rings, inside → out:\n{food} · {threat} · {prey} · {obstacle}\nBrighter = stronger.',
  decision: '{decision} arrow = where it decided to go.',
  intent: 'Where this player is steering its mouse.',
};

/** Explanation (markup) for a label, or undefined. Handles "food x" / "danger y" style input names. */
export function explain(label: string): string | undefined {
  const k = label.trim().toLowerCase().replace(/^[●○]\s*/, '');
  if (TERMS[k]) return TERMS[k];
  if (FIELD_STRATEGY[k]) return strategyTip(k);
  if (ALGORITHM[k]) return algorithmTip(k);
  const axis = k.match(/^(.*) ([xy])$/);
  if (axis && TERMS[axis[1]]) return `${TERMS[axis[1]]}${AXIS}`;
  const word = k.split(/[\s·]/)[0];
  return TERMS[word] ?? (ALGORITHM[word] ? algorithmTip(word) : undefined);
}

const escHtml = (t: string): string => t.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');

/** Colour of a {word}; `<name>-base` (a tuned built-in's original) is its built-in's, darker. */
function colorOf(w: string): string | undefined {
  if (COLORS[w]) return COLORS[w];
  const base = w.endsWith('-base') ? COLORS[w.slice(0, -5)] : undefined;
  if (!base) return undefined;
  const c = parseInt(base.slice(1), 16);
  const ch = (k: number) => Math.floor((((c >> k) & 0xff) * 3) / 5);
  return `rgb(${ch(16)},${ch(8)},${ch(0)})`;
}

/** Tooltip markup → HTML. The first line is the title. */
export function formatTip(text: string): string {
  const lines = escHtml(text).split('\n').map((l) =>
    l
      .replace(/\*\*(.+?)\*\*/g, '<b>$1</b>')
      .replace(/`([^`]+)`/g, '<kbd>$1</kbd>')
      .replace(/\{\+\}/g, '<b style="color:#6ee7ff">+</b>')
      .replace(/\{-\}/g, '<b style="color:#ff7a59">−</b>')
      .replace(/\{([a-z !][a-z !-]*)\}/g, (m, w: string) => (colorOf(w) ? `<b style="color:${colorOf(w)}">${w}</b>` : m)),
  );
  return `<div class="tt-title">${lines[0]}</div>${lines.slice(1).map((l) => `<div>${l}</div>`).join('')}`;
}


// ---- canvas hit boxes ------------------------------------------------------

export interface TipBox { x: number; y: number; w: number; h: number; text: string }

/** Register the box of a just-drawn fillText (uses the context's current font and alignment). */
export function addTip(list: TipBox[], c: CanvasRenderingContext2D, label: string, x: number, y: number, text = explain(label)): void {
  if (!text) return;
  const m = c.measureText(label);
  const w = m.width, h = m.actualBoundingBoxAscent + m.actualBoundingBoxDescent + 4;
  const x0 = c.textAlign === 'right' || c.textAlign === 'end' ? x - w : c.textAlign === 'center' ? x - w / 2 : x;
  const y0 = c.textBaseline === 'middle' ? y - h / 2 : c.textBaseline === 'top' ? y : y - h;
  list.push({ x: x0 - 2, y: y0, w: w + 4, h, text });
}

export function tipAt(list: TipBox[], x: number, y: number): string | undefined {
  for (let i = list.length - 1; i >= 0; i--) {
    const b = list[i];
    if (x >= b.x && x <= b.x + b.w && y >= b.y && y <= b.y + b.h) return b.text;
  }
  return undefined;
}

// ---- the tooltip element ---------------------------------------------------

let el: HTMLDivElement | null = null;

export function showTip(text: string | undefined, clientX: number, clientY: number): void {
  if (!el) {
    el = document.createElement('div');
    el.className = 'hovertip';
    document.body.appendChild(el);
  }
  if (!text) { el.style.display = 'none'; return; }
  el.innerHTML = formatTip(text);
  el.style.display = 'block';
  const r = el.getBoundingClientRect();
  const x = Math.min(clientX + 14, innerWidth - r.width - 8);
  let y = clientY + 18 + r.height > innerHeight ? clientY - r.height - 10 : clientY + 18;
  y = Math.max(8, Math.min(y, innerHeight - r.height - 8));
  el.style.left = `${x}px`;
  el.style.top = `${y}px`;
}

export function hideTip(): void {
  if (el) el.style.display = 'none';
}

/** Hover help for every element with data-tip (also ones created later). */
export function initTips(): void {
  // A click usually changes the screen (menu closes, panel opens): drop any tip.
  addEventListener('pointerdown', () => hideTip(), true);
  addEventListener('mousemove', (e) => {
    const t = (e.target as HTMLElement).closest?.<HTMLElement>('[data-tip]');
    if (t) showTip(t.dataset.tip, e.clientX, e.clientY);
    else if (!(e.target as HTMLElement).closest?.('canvas')) hideTip();
  });
}

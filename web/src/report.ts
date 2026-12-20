import { strategyTip } from './tips';
import type { AgentStats, PlayerMeta, Report, ReportActions } from './types';

// Post-game analysis: KPIs, strategy comparison, interactive time series,
// elimination matrix, per-player distributions, sortable player table.

const css = (c: number): string => `rgb(${c & 255},${(c >> 8) & 255},${(c >> 16) & 255})`;
const fmtTime = (s: number): string => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`;
const fmt = (v: number, d = 0): string => (Math.abs(v) >= 10000 ? (v / 1000).toFixed(1) + 'k' : v.toFixed(d));
const ESC: Record<string, string> = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' };
const esc = (s: unknown): string => String(s).replace(/[&<>"]/g, (c) => ESC[c] ?? c);
const dot = (c: string): string => `<span class="dot" style="background:${c}"></span>`;

export function renderReport(el: HTMLElement, R: Report, players: PlayerMeta[], actions: ReportActions): void {
  const q = (s: string) => el.querySelector<HTMLElement>(s)!;
  const secsPerSample = R.sample_every / R.tick_rate;
  const scolor: Record<string, string> = {};
  const algoOf: Record<string, string> = {};
  for (const a of R.agents) {
    if (!(a.strategy in scolor)) scolor[a.strategy] = css(players[a.id]?.scolor ?? 0xffffff);
    algoOf[a.strategy] = players[a.id]?.kind ?? a.strategy;
  }
  const strats = [...R.strategies].sort((a, b) => b.mass_share - a.mass_share);
  const winner = strats[0];
  const topPeak = R.agents.reduce((a, b) => (b.peak > a.peak ? b : a), R.agents[0]);
  const longest = R.agents.reduce((a, b) => (b.longest_life_s > a.longest_life_s ? b : a), R.agents[0]);
  const human = R.agents.find((a) => a.human);
  const totalKills = R.strategies.reduce((s, x) => s + x.kills, 0);
  const maxShare = Math.max(0.000001, ...strats.map((s) => s.mass_share));

  el.innerHTML = `
    <h2 id="report-summary">Match report</h2>
    <div class="hint">${fmtTime(R.ticks / R.tick_rate)} played · ${R.agents.length} player${R.agents.length === 1 ? '' : 's'} · ${R.strategies.length} ${R.strategies.length === 1 ? 'strategy' : 'strategies'}</div>
    <div class="kpis">
      ${kpi('Dominant strategy', `${dot(scolor[winner.name])}${esc(winner.name)}`, `${(winner.mass_share * 100).toFixed(1)}% of all mass on average`)}
      ${kpi('Biggest player', fmt(topPeak.peak), who(topPeak))}
      ${kpi('Longest life', fmtTime(longest.longest_life_s), who(longest))}
      ${human ? kpi('You', fmt(human.peak) + ' peak', `${human.kills} kills · ${human.deaths} deaths · rank #${1 + R.agents.filter((a) => a.avg_mass > human.avg_mass).length} by avg mass`) : kpi('Eliminations', totalKills, `${(totalKills / (Math.max(1, R.ticks) / R.tick_rate / 60)).toFixed(1)} per minute`)}
    </div>

    <h3>Strategies</h3>
    <div class="scrollx"><table class="strat">
      <tr><th data-tip="**Algorithm**: the code that decides.\n**Strategy**: one set of weights for it.">Algorithm · strategy</th><th>Bots</th><th style="width:28%" data-tip="**Share of all mass**&#10;Of all the mass held by players, how much this strategy's bots held, averaged over the game.&#10;The fairest single score: it is not inflated by bot count alone.">Avg share of total mass</th><th data-tip="**Average mass**&#10;Per bot, over the whole game. Time spent dead counts as 0.">Avg mass</th><th data-tip="**Average peak**&#10;The biggest each bot ever got, averaged.">Avg peak</th><th data-tip="**Best**&#10;The biggest any of these bots got.">Best</th><th data-tip="**Kills**&#10;Players eaten completely.">Kills</th><th data-tip="**Deaths**&#10;Times eaten completely.">Deaths</th><th data-tip="**K/D**&#10;Kills per death.">K/D</th><th data-tip="**Average life**&#10;From spawn until eaten (or the end of the game).">Avg life</th><th data-tip="**Pellets per minute**&#10;How busy the bots were farming food.">Pellets/min</th></tr>
      ${strats.map((s) => `<tr>
        <td data-tip="${esc(strategyTip(s.name, algoOf[s.name]))}">${dot(scolor[s.name])}${algoOf[s.name] && algoOf[s.name] !== s.name ? `<span class="sub">${esc(algoOf[s.name])} · </span>` : ''}${esc(s.name)}</td><td>${s.count}</td>
        <td><div class="sbar"><div style="width:${(s.mass_share / maxShare) * 100}%;background:${scolor[s.name]}"></div><span>${(s.mass_share * 100).toFixed(1)}%</span></div></td>
        <td>${fmt(s.avg_mass)}</td><td>${fmt(s.avg_peak)}</td><td>${fmt(s.best_peak)}</td>
        <td>${s.kills}</td><td>${s.deaths}</td><td>${(s.kills / Math.max(1, s.deaths)).toFixed(2)}</td>
        <td>${fmtTime(s.avg_life_s)}</td><td>${s.pellets_per_min.toFixed(0)}</td></tr>`).join('')}
    </table></div>

    <div id="report-trends" class="grid2">
      <div><h3>Share of total mass over time</h3><div class="chart" id="cShare"></div><div class="legend" id="lShare"></div></div>
      <div><h3>Top 10 players · mass over time</h3><div class="chart" id="cTop"></div><div class="legend" id="lTop"></div></div>
    </div>

    <div id="report-matchups" class="grid2 fitfirst">
      <div><h3>Who eliminated whom <span class="sub">row ate column · % of row's kills</span></h3><div id="matrix" class="scrollx"></div></div>
      <div><h3>Peak mass per player <span class="sub">each dot is a player · log scale</span></h3><div class="chart" id="cDist"></div></div>
    </div>

    <h3 id="report-players">Players <span class="sub">Sort by column${actions.follow ? ' · click a player to follow' : ''}</span></h3>
    <div class="scroll"><table id="agents"></table></div>

    <h3 id="report-kills">Biggest players eaten <span class="sub">${actions.seek ? 'click one to watch it happen' : actions.follow ? 'click one to follow the eater' : ''}</span></h3>
    <div class="feed" id="feed"></div>
  `;

  // --- share over time: stacked area
  const order = strats.map((s) => s.name);
  const shareSeries = order.map((n) => R.strategies.find((s) => s.name === n)!.share_series.map((v) => v / 1000));
  stackedArea(q('#cShare'), shareSeries, order.map((n) => scolor[n]), order, secsPerSample);
  q('#lShare').innerHTML = order.map((n) => `<span>${dot(scolor[n])}${esc(n)}</span>`).join('');

  // --- top players
  const top = [...R.agents].sort((a, b) => b.peak - a.peak).slice(0, 10);
  lineChart(q('#cTop'), top.map((a) => a.series), top.map((a) => css(players[a.id]?.scolor ?? 0xffffff)), top.map((a) => `${a.name} (${a.strategy})`), secsPerSample);
  const lt = q('#lTop');
  lt.innerHTML = top.map((a) => `<span class="${actions.follow ? 'click' : ''}" data-id="${a.id}">${dot(css(players[a.id]?.scolor ?? 0xffffff))}${esc(a.name)}</span>`).join('');
  lt.onclick = (e) => { const s = (e.target as HTMLElement).closest<HTMLElement>('[data-id]'); if (s) actions.follow?.(+s.dataset.id!); };

  // --- kill matrix heatmap
  const ns = R.strategies.length;
  const names = R.strategies.map((s) => s.name);
  const idx = order.map((n) => names.indexOf(n));
  let mx = '<table class="matrix"><tr><th></th>' + idx.map((j) => `<th title="${esc(names[j])}">${dot(scolor[names[j]])}<small>${esc(names[j])}</small></th>`).join('') + '<th>total</th></tr>';
  for (const i of idx) {
    const row = idx.map((j) => R.kill_matrix[i * ns + j]);
    const tot = row.reduce((a, b) => a + b, 0);
    mx += `<tr><td>${dot(scolor[names[i]])}${esc(names[i])}</td>` + row.map((v) => {
      const p = tot ? v / tot : 0;
      return `<td style="background:rgba(110,231,255,${(p * 0.9).toFixed(3)});color:${p > 0.45 ? '#061018' : ''}" title="${v} eliminations">${v ? Math.round(p * 100) + '%' : '·'}</td>`;
    }).join('') + `<td class="tot">${tot}</td></tr>`;
  }
  q('#matrix').innerHTML = mx + '</table>';

  // --- distribution strip plot
  stripPlot(q('#cDist'), order, order.map((n) => R.agents.filter((a) => a.strategy === n).map((a) => ({ v: a.peak, a }))), scolor, actions.follow);

  // --- agents table
  type Col = [string, string, (a: AgentStats) => string | number];
  const cols: Col[] = [
    ['name', 'Player', (a) => `${dot(css(players[a.id]?.scolor ?? 0xffffff))}${esc(a.name)}`],
    ['strategy', 'Strategy', (a) => `${dot(scolor[a.strategy])}${esc(a.strategy)}`],
    ['series', 'Mass over time', (a) => sparkline(a.series, scolor[a.strategy])],
    ['peak', 'Peak', (a) => fmt(a.peak)],
    ['avg_mass', 'Avg', (a) => fmt(a.avg_mass)],
    ['alive_pct', 'Alive', (a) => a.alive_pct.toFixed(0) + '%'],
    ['kills', 'Kills', (a) => a.kills],
    ['deaths', 'Deaths', (a) => a.deaths],
    ['longest_life_s', 'Longest life', (a) => fmtTime(a.longest_life_s)],
    ['pellets', 'Pellets', (a) => a.pellets],
    ['mass_eaten', 'Mass eaten', (a) => fmt(a.mass_eaten)],
    ['splits', 'Splits', (a) => a.splits],
    ['ejects', 'Ejects', (a) => a.ejects],
    ['virus_pops', 'Pops', (a) => a.virus_pops],
  ];
  let sortKey = 'avg_mass', dir = -1;
  const table = q('#agents');
  const drawTable = () => {
    const rows = [...R.agents].sort((a, b) => {
      const x = a[sortKey], y = b[sortKey];
      return (typeof x === 'string' ? x.localeCompare(String(y)) : Number(x) - Number(y)) * dir;
    });
    table.innerHTML = '<tr>' + cols.map(([k, t]) => `<th data-k="${k}">${t}${k === sortKey ? (dir < 0 ? ' ▾' : ' ▴') : ''}</th>`).join('') + '</tr>' +
      rows.map((a) => `<tr class="${actions.follow ? 'click' : ''}${a.human ? ' human' : ''}" data-id="${a.id}">` + cols.map((c) => `<td>${c[2](a)}</td>`).join('') + '</tr>').join('');
  };
  table.onclick = (e) => {
    const target = e.target as HTMLElement;
    const th = target.closest('th');
    if (th && th.dataset.k && th.dataset.k !== 'series') {
      dir = sortKey === th.dataset.k ? -dir : -1;
      sortKey = th.dataset.k;
      return drawTable();
    }
    const tr = target.closest<HTMLElement>('tr[data-id]');
    if (tr) actions.follow?.(+tr.dataset.id!);
  };
  drawTable();

  // --- kill feed: biggest victims first
  const feed = q('#feed');
  // Biggest victims first, by how big they were in the life that ended.
  const kills = [...R.kill_feed].sort((a, b) => b[3] - a[3]).slice(0, 14);
  const pl = (id: number) => `${dot(css(players[id]?.scolor ?? 0))}<b>${esc(R.agents[id].name)}</b>`;
  feed.innerHTML = kills.length ? kills.map(([t, k, v, m]) =>
    `<div class="${actions.follow ? 'click' : ''}" data-t="${t}" data-k="${k}"><span class="time">${fmtTime(t / R.tick_rate)}</span>${pl(k)} ate ${pl(v)} <span class="sub">which had reached ${fmt(m)}</span></div>`).join('')
    : '<div class="sub">No eliminations yet.</div>';
  feed.onclick = (e) => {
    const d = (e.target as HTMLElement).closest<HTMLElement>('[data-t]');
    if (!d) return;
    if (actions.seek) actions.seek(Math.max(0, +d.dataset.t! - R.tick_rate * 4), +d.dataset.k!);
    else actions.follow?.(+d.dataset.k!);
  };
}

/** "hunter 13", plus its strategy only when the name doesn't already say it. */
function who(a: AgentStats): string {
  return esc(a.name) + (a.name.startsWith(a.strategy) ? '' : ` · ${esc(a.strategy)}`);
}

function kpi(label: string, value: string | number, sub: string): string {
  return `<div class="kpi"><div class="kl">${label}</div><div class="kv">${value}</div><div class="ks">${sub}</div></div>`;
}

function sparkline(series: number[], color: string): string {
  const n = 48, w = 110, h = 22;
  const step = Math.max(1, series.length / n);
  const pts: string[] = [];
  let max = 1;
  for (const v of series) max = Math.max(max, v);
  for (let i = 0; i < series.length; i += step) {
    const v = series[Math.floor(i)];
    pts.push(`${((i / Math.max(1, series.length - 1)) * w).toFixed(1)},${(h - 1 - (v / max) * (h - 2)).toFixed(1)}`);
  }
  return `<svg width="${w}" height="${h}" class="spark"><polyline fill="none" stroke="${color}" stroke-width="1.4" points="${pts.join(' ')}"/></svg>`;
}

// ---- canvas chart helpers ------------------------------------------------

interface ChartCtx { c: HTMLCanvasElement; g: CanvasRenderingContext2D; w: number; h: number; tip: HTMLElement; pad: { l: number; r: number; t: number; b: number } }

function setup(host: HTMLElement, height = 240): ChartCtx {
  host.innerHTML = '<canvas></canvas><div class="tip hidden"></div>';
  const c = host.querySelector('canvas')!;
  const dpr = Math.min(devicePixelRatio || 1, 2);
  const w = host.clientWidth || 500;
  c.width = w * dpr; c.height = height * dpr;
  c.style.height = height + 'px';
  const g = c.getContext('2d')!;
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { c, g, w, h: height, tip: host.querySelector<HTMLElement>('.tip')!, pad: { l: 46, r: 12, t: 10, b: 24 } };
}

function axes(ctx: ChartCtx, xMax: number, yMax: number, yFmt: (v: number) => string, yTicks = 4): void {
  const { g, w, h, pad } = ctx;
  g.font = '11px ui-sans-serif, system-ui, sans-serif';
  g.fillStyle = '#8592b8';
  g.strokeStyle = 'rgba(120,150,220,0.12)';
  g.lineWidth = 1;
  g.textAlign = 'right'; g.textBaseline = 'middle';
  for (let i = 0; i <= yTicks; i++) {
    const v = (yMax * i) / yTicks, y = h - pad.b - ((h - pad.t - pad.b) * i) / yTicks;
    g.beginPath(); g.moveTo(pad.l, y); g.lineTo(w - pad.r, y); g.stroke();
    g.fillText(yFmt(v), pad.l - 6, y);
  }
  g.textAlign = 'center'; g.textBaseline = 'top';
  const xt = [5, 10, 15, 30, 60, 120, 300, 600, 900, 1800].find((s) => xMax / s <= 7) ?? 3600;
  for (let s = 0; s <= xMax; s += xt) g.fillText(fmtTime(s), pad.l + ((w - pad.l - pad.r) * s) / xMax, h - pad.b + 6);
}

function hover(ctx: ChartCtx, n: number, secsPerSample: number, render: (i: number) => string): void {
  const { c, w, pad, tip } = ctx;
  const base = ctx.g.getImageData(0, 0, c.width, c.height);
  c.onmousemove = (e) => {
    const r = c.getBoundingClientRect();
    const x = e.clientX - r.left;
    const i = Math.round(((x - pad.l) / (w - pad.l - pad.r)) * (n - 1));
    if (i < 0 || i >= n) return leave();
    ctx.g.putImageData(base, 0, 0);
    const px = pad.l + ((w - pad.l - pad.r) * i) / Math.max(1, n - 1);
    ctx.g.strokeStyle = 'rgba(255,255,255,0.5)';
    ctx.g.beginPath(); ctx.g.moveTo(px, pad.t); ctx.g.lineTo(px, ctx.h - pad.b); ctx.g.stroke();
    tip.innerHTML = `<b>${fmtTime(i * secsPerSample)}</b>` + render(i);
    tip.classList.remove('hidden');
    const tw = tip.offsetWidth;
    tip.style.left = (px + 14 + tw > w ? px - 14 - tw : px + 14) + 'px';
    tip.style.top = '8px';
  };
  const leave = () => { ctx.g.putImageData(base, 0, 0); tip.classList.add('hidden'); };
  c.onmouseleave = leave;
}

function stackedArea(host: HTMLElement, series: number[][], colors: string[], labels: string[], secsPerSample: number): void {
  const ctx = setup(host);
  const { g, w, h, pad } = ctx;
  const n = series[0]?.length ?? 0;
  if (n < 2) return;
  const X = (i: number) => pad.l + ((w - pad.l - pad.r) * i) / (n - 1);
  const Y = (v: number) => h - pad.b - (h - pad.t - pad.b) * v;
  axes(ctx, (n - 1) * secsPerSample, 1, (v) => Math.round(v * 100) + '%');
  const acc = new Float32Array(n);
  series.forEach((s, k) => {
    g.beginPath();
    for (let i = 0; i < n; i++) g.lineTo(X(i), Y(acc[i] + s[i]));
    for (let i = n - 1; i >= 0; i--) g.lineTo(X(i), Y(acc[i]));
    g.closePath();
    g.fillStyle = colors[k]; g.globalAlpha = 0.85; g.fill(); g.globalAlpha = 1;
    for (let i = 0; i < n; i++) acc[i] += s[i];
  });
  hover(ctx, n, secsPerSample, (i) =>
    series.map((s, k): [number, number] => [k, s[i]]).sort((a, b) => b[1] - a[1])
      .map(([k, v]) => `<div>${dot(colors[k])}${esc(labels[k])}<span>${(v * 100).toFixed(1)}%</span></div>`).join(''));
}

function lineChart(host: HTMLElement, series: number[][], colors: string[], labels: string[], secsPerSample: number): void {
  const ctx = setup(host);
  const { g, w, h, pad } = ctx;
  const n = Math.max(...series.map((s) => s.length));
  if (n < 2) return;
  const yMax = niceMax(Math.max(1, ...series.flat()));
  const X = (i: number) => pad.l + ((w - pad.l - pad.r) * i) / (n - 1);
  const Y = (v: number) => h - pad.b - ((h - pad.t - pad.b) * v) / yMax;
  axes(ctx, (n - 1) * secsPerSample, yMax, (v) => fmt(v));
  g.lineWidth = 1.6; g.lineJoin = 'round';
  series.forEach((s, k) => {
    g.strokeStyle = colors[k];
    g.beginPath();
    s.forEach((v, i) => (i ? g.lineTo(X(i), Y(v)) : g.moveTo(X(i), Y(v))));
    g.stroke();
  });
  hover(ctx, n, secsPerSample, (i) =>
    series.map((s, k): [number, number] => [k, s[i] ?? 0]).sort((a, b) => b[1] - a[1]).filter((x) => x[1] > 0)
      .map(([k, v]) => `<div>${dot(colors[k])}${esc(labels[k])}<span>${fmt(v)}</span></div>`).join('') || '<div class="sub">all dead</div>');
}

interface Dot { v: number; a: AgentStats }

function stripPlot(host: HTMLElement, names: string[], groups: Dot[][], scolor: Record<string, string>, onClick: ((id: number) => void) | null): void {
  const ctx = setup(host);
  const { g, c, w, h, tip } = ctx;
  const pad = { l: 92, r: 14, t: 10, b: 24 };
  const all = groups.flat().map((p) => p.v).filter((v) => v > 0);
  const lo = Math.log10(Math.max(5, Math.min(...all))), hi = Math.log10(niceMax(Math.max(...all)));
  const X = (v: number) => pad.l + ((w - pad.l - pad.r) * (Math.log10(Math.max(v, 5)) - lo)) / (hi - lo || 1);
  const rowH = (h - pad.t - pad.b) / names.length;
  g.font = '11px ui-sans-serif, system-ui, sans-serif';
  g.strokeStyle = 'rgba(120,150,220,0.12)';
  g.fillStyle = '#8592b8';
  g.textAlign = 'center'; g.textBaseline = 'top';
  for (let e = Math.floor(lo); e <= hi; e++) {
    for (const m of [1, 3]) {
      const v = m * 10 ** e;
      if (Math.log10(v) > hi || Math.log10(v) < lo) continue;
      g.beginPath(); g.moveTo(X(v), pad.t); g.lineTo(X(v), h - pad.b); g.stroke();
      g.fillText(fmt(v), X(v), h - pad.b + 6);
    }
  }
  const pts: { x: number; y: number; a: AgentStats }[] = [];
  // deterministic jitter
  let seed = 7;
  const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
  groups.forEach((grp, k) => {
    const cy = pad.t + rowH * (k + 0.5);
    g.textAlign = 'right'; g.textBaseline = 'middle'; g.fillStyle = '#aab6dc';
    g.fillText(names[k], pad.l - 10, cy);
    const sorted = grp.map((p) => p.v).sort((a, b) => a - b);
    if (sorted.length) {
      const med = sorted[Math.floor(sorted.length / 2)];
      g.strokeStyle = 'rgba(255,255,255,0.7)'; g.lineWidth = 2;
      g.beginPath(); g.moveTo(X(med), cy - rowH * 0.42); g.lineTo(X(med), cy + rowH * 0.42); g.stroke();
      g.lineWidth = 1; g.strokeStyle = 'rgba(120,150,220,0.12)';
    }
    g.fillStyle = scolor[names[k]];
    g.globalAlpha = 0.75;
    for (const p of grp) {
      const x = X(p.v), y = cy + (rnd() - 0.5) * rowH * 0.7;
      g.beginPath(); g.arc(x, y, 3, 0, Math.PI * 2); g.fill();
      pts.push({ x, y, a: p.a });
    }
    g.globalAlpha = 1;
  });
  const find = (e: MouseEvent) => {
    const r = c.getBoundingClientRect();
    const mx = e.clientX - r.left, my = e.clientY - r.top;
    let best: (typeof pts)[number] | null = null, bd = 64;
    for (const p of pts) { const d = (p.x - mx) ** 2 + (p.y - my) ** 2; if (d < bd) { bd = d; best = p; } }
    return best;
  };
  c.onmousemove = (e) => {
    const p = find(e);
    c.style.cursor = p && onClick ? 'pointer' : '';
    if (!p) return tip.classList.add('hidden');
    tip.innerHTML = `<b>${esc(p.a.name)}</b><div>${esc(p.a.strategy)}<span>peak ${fmt(p.a.peak)}</span></div><div>kills<span>${p.a.kills}</span></div>`;
    tip.classList.remove('hidden');
    tip.style.left = Math.min(p.x + 12, w - 170) + 'px';
    tip.style.top = Math.max(0, p.y - 50) + 'px';
  };
  c.onmouseleave = () => tip.classList.add('hidden');
  c.onclick = (e) => { const p = find(e); if (p) onClick?.(p.a.id); };
}

function niceMax(v: number): number {
  const e = 10 ** Math.floor(Math.log10(v));
  for (const m of [1, 1.5, 2, 3, 5, 7.5, 10]) if (v <= m * e) return m * e;
  return 10 * e;
}

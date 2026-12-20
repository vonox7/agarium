import { budget, invalidPlan, nextStep, plans, type Pace, type Round, type Search, type Winner } from './exploration';

const el = (id: string) => document.getElementById(id)!;
const hide = (id: string, value: boolean) => el(id).classList.toggle('hidden', value);
const duration = (s: number) => {
  const minutes = Math.ceil(s / 60);
  if (s < 60) return `${Math.ceil(s)} s`;
  if (minutes < 60) return `${minutes} min`;
  return `${Math.floor(minutes / 60)} h ${minutes % 60} min`;
};

export function initPlan(plan: Round[], update: () => void) {
  function edit(rounds: Round[]) {
    plan.splice(0, plan.length, ...structuredClone(rounds));
    update();
  }
  el('explorePresets').onclick = e => {
    const name = (e.target as HTMLElement).closest('button')?.textContent;
    if (name && plans[name]) edit(plans[name]);
  };
  el('exploreRounds').oninput = e => {
    const input = e.target as HTMLInputElement;
    plan[Number(input.dataset.row)][input.dataset.key as keyof Round] = Number(input.value);
    update();
  };
  el('exploreAdd').onclick = () => edit([...plan, { count: Math.max(2, Math.floor(plan.at(-1)!.count / 4)), train: 3, games: 24 }]);
  el('exploreRemove').onclick = () => edit(plan.slice(0, -1));
}

// Rebuild inputs only on structural changes, so editing numbers keeps focus.
function renderRows(plan: Round[], locked: boolean) {
  const table = el('exploreRounds') as HTMLTableElement;
  if (table.rows.length !== plan.length + 1) {
    table.innerHTML = '<thead><tr><th>Round</th><th>Starts</th><th>+ Generations</th><th>Test games</th><th>Keep</th><th>Time</th></tr></thead><tbody>' +
      plan.map((_, i) => {
        const input = (key: keyof Round, label: string, min: number, max: number) =>
          `<td><input aria-label="Round ${i + 1} ${label}" type="number" min="${min}" max="${max}" data-row="${i}" data-key="${key}"></td>`;
        return `<tr><td>${i + 1}</td>${input('count', 'starts', 2, 128)}${input('train', 'additional generations', 1, 20)}${input('games', 'test games', 2, 96)}<td></td><td></td></tr>`;
      }).join('') + '</tbody>';
  }
  table.querySelectorAll('input').forEach(input => {
    const value = plan[Number(input.dataset.row)][input.dataset.key as keyof Round];
    if (Number(input.value) !== value) input.value = String(value);
    input.disabled = locked;
  });
  return table;
}

function standings(s: Search | Winner) {
  return s.rankings.map((board, i) => {
    const keep = s.plan[i + 1]?.count ?? 1;
    const complete = board.length === s.plan[i].count;
    const rows = board.map((r, k) => {
      const percent = 100 * r.ratio / Math.max(0.001, board[0].ratio);
      const status = k >= keep ? (complete ? 'Out' : 'Below cut') : !complete ? 'Top ' + keep : keep === 1 ? 'Winner' : 'Advanced';
      return `<tr class="${k < keep ? 'advance' : ''}"><td>${k + 1}</td><td>#${r.id}</td>
        <td><i class="scoreBar" style="width:${percent * 0.6}%"></i>${r.ratio.toFixed(3)}×</td><td>±${r.se.toFixed(3)}</td><td>${status}</td></tr>`;
    }).join('');
    return `<details data-round="${i}" ${complete ? '' : 'open'}><summary>Round ${i + 1} · ${board.length}/${s.plan[i].count} tested${board.length ? ' · ' + (complete ? 'best' : 'leading') + ' #' + board[0].id : ''}</summary>
      ${rows ? `<div class="exploreScroll"><table class="labparts"><thead><tr><th>Rank</th><th>Start</th><th>Score</th><th>SE</th><th>Cut</th></tr></thead><tbody>${rows}</tbody></table></div>` : '<p class="hint">Scores appear after each start finishes its training and test games.</p>'}
      </details>`;
  }).reverse().join('');
}

export function showWinner(winner: Winner | null) {
  hide('exploreWinner', !winner);
  if (!winner) return;
  el('exploreWinner').innerHTML = `<summary>Start #${winner.id} won out of ${winner.plan[0].count} · ${duration(winner.elapsed)} exploring</summary>
    <p>Round scores selected the winner. The chart uses independent tests.</p>${standings(winner)}`;
}

export function drawPlan(plan: Round[], search: Search | null, batch: number, workers: number, pace: Partial<Pace>, measuring: boolean, warning: string) {
  const locked = !!search || measuring;
  hide('exploreEdit', locked);
  hide('exploreCalibrate', !!search);
  hide('exploreMeter', !search);
  hide('explorePresets', locked);
  hide('exploreHelp', !!search);
  const measure = el('exploreCalibrate') as HTMLButtonElement;
  measure.disabled = measuring;
  measure.textContent = measuring ? 'Measuring…' : 'Measure speed';
  (el('exploreRemove') as HTMLButtonElement).disabled = plan.length <= 1;
  (el('exploreAdd') as HTMLButtonElement).disabled = plan.length >= 4 || plan.at(-1)!.count <= 2;
  el('explorePresets').querySelectorAll('button').forEach(b => b.classList.toggle('on', JSON.stringify(plans[b.textContent!]) === JSON.stringify(plan)));
  const issue = invalidPlan(plan);
  el('exploreWarning').textContent = issue || warning;
  const step = search && nextStep(search);
  const est = budget(plan, batch, workers, { train: pace.train ?? 1, test: pace.test ?? pace.train ?? 1 }, search ?? undefined);
  const table = renderRows(plan, locked);
  est.rows.forEach((row, i) => {
    const tr = table.rows[i + 1];
    tr.className = !step ? '' : step.index === i ? 'active' : step.index > i ? 'completed' : '';
    tr.cells[4].textContent = String(plan[i + 1]?.count ?? 1);
    tr.cells[5].textContent = issue ? '—' : duration(row.seconds);
  });
  el('exploreTitle').textContent = step ? `Round ${step.index + 1} of ${plan.length} · Start #${step.entrant.id}` : 'Train several bots, then keep the strongest';
  el('etaLabel').textContent = search ? 'Time left to winner' : 'Time to winner';
  el('exploreETA').textContent = issue ? '—' : '~' + duration(est.seconds);
  el('paceLabel').textContent = measuring ? 'Timing games on this device…' : pace.train ? 'Based on measured speed' : 'Rough · assumes 1 s per game per worker';
  el('exploreGames').textContent = issue ? '—' : (search ? est.done.toLocaleString() + ' / ' : '') + est.total.toLocaleString();
  el('exploreBatch').textContent = `${batch} games per generation · ${workers} workers`;
  el('exploreGen').textContent = issue ? '—' : `Gen ${est.generations}`;
  if (search && step) {
    (el('exploreProgress') as HTMLProgressElement).value = est.done / est.total;
    el('exploreNow').textContent = `${step.testing ? 'Testing after generation ' + step.gen : 'Training generation ' + (step.gen + 1)} · ${step.games} games · ${duration(search.elapsed)} elapsed`;
  }
  const live = el('exploreLive');
  const key = search ? search.rankings.map(board => board.length).join('-') : '';
  if (live.dataset.key !== key) {
    const open = Array.from(live.querySelectorAll('details[open]'), d => d.getAttribute('data-round'));
    live.dataset.key = key;
    live.innerHTML = search ? standings(search) : '';
    live.querySelectorAll('details').forEach(d => { if (open.includes(d.dataset.round!)) d.open = true; });
  }
}

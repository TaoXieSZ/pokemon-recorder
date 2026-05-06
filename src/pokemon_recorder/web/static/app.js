/* Pokemon Recorder Dashboard — vanilla JS */

const battleList = document.getElementById('battle-list');
const videoEl = document.getElementById('player');
const turnsBody = document.getElementById('turns-body');
const turnsHeading = document.getElementById('turns-heading');

let currentBattle = null;

// ---------------------------------------------------------------------------
// Load battle list on page load
// ---------------------------------------------------------------------------

async function loadBattles() {
  try {
    const res = await fetch('/api/battles');
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const battles = await res.json();
    renderBattleList(battles);
  } catch (err) {
    battleList.innerHTML = `<li style="color:#e94560">Failed to load battles: ${err.message}</li>`;
  }
}

function renderBattleList(battles) {
  battleList.innerHTML = '';
  if (battles.length === 0) {
    battleList.innerHTML = '<li style="opacity:0.5">No battles recorded yet.</li>';
    return;
  }
  for (const b of battles) {
    const li = document.createElement('li');
    const turns = b.turn_count === 1 ? '1 turn' : `${b.turn_count} turns`;
    const winner = b.winner ? ` · ${b.winner} wins` : '';
    li.textContent = `${b.id}`;
    li.title = `${turns}${winner}\n${b.generated_at}`;
    li.dataset.id = b.id;
    li.addEventListener('click', () => selectBattle(b.id, li));
    battleList.appendChild(li);
  }
}

// ---------------------------------------------------------------------------
// Select a battle
// ---------------------------------------------------------------------------

async function selectBattle(id, liEl) {
  // Highlight selection
  document.querySelectorAll('#battle-list li').forEach(el => el.classList.remove('selected'));
  liEl.classList.add('selected');

  try {
    const res = await fetch(`/api/battles/${encodeURIComponent(id)}`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const battle = await res.json();
    currentBattle = battle;
    renderBattle(battle);
  } catch (err) {
    turnsBody.innerHTML = `<tr><td colspan="9" style="color:#e94560">Failed to load battle: ${err.message}</td></tr>`;
  }
}

function renderBattle(battle) {
  // Set video source
  videoEl.src = `/api/video/${encodeURIComponent(battle.id)}`;
  videoEl.load();

  // Heading
  const winner = battle.winner ? ` — Winner: ${battle.winner}` : '';
  turnsHeading.textContent = `Turns (${battle.turns.length})${winner}`;

  // Render turns table
  turnsBody.innerHTML = '';
  if (battle.turns.length === 0) {
    turnsBody.innerHTML = '<tr><td colspan="9" style="opacity:0.5">No turns detected.</td></tr>';
    return;
  }
  for (const turn of battle.turns) {
    const tr = document.createElement('tr');

    const seekBtn = document.createElement('button');
    seekBtn.className = 'seek-btn';
    seekBtn.textContent = 'Seek';
    seekBtn.addEventListener('click', () => {
      if (battle.video && battle.video.fps && turn.frame_range) {
        videoEl.currentTime = turn.frame_range[0] / battle.video.fps;
        videoEl.play().catch(() => {});
      }
    });

    const cells = [
      turn.index,
      turn.actor_pokemon || '',
      turn.move || '',
      turn.target_pokemon || '',
      turn.damage !== null && turn.damage !== undefined ? turn.damage : '',
      turn.crit_flag ? 'yes' : '',
      turn.miss_flag ? 'yes' : '',
      turn.faint_event || '',
    ];

    for (const val of cells) {
      const td = document.createElement('td');
      td.textContent = val;
      tr.appendChild(td);
    }

    const seekTd = document.createElement('td');
    seekTd.appendChild(seekBtn);
    tr.appendChild(seekTd);

    turnsBody.appendChild(tr);
  }
}

// ---------------------------------------------------------------------------
// Boot
// ---------------------------------------------------------------------------

loadBattles();

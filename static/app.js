// FloodCast — client logic: live slider readouts, example autofill, prediction.

// Keep slider value badges in sync.
document.querySelectorAll('input[type="range"]').forEach((slider) => {
  const badge = document.getElementById('v-' + slider.dataset.key);
  slider.addEventListener('input', () => { badge.textContent = slider.value; });
});

// Load a real historical month into the form.
document.querySelectorAll('.chip[data-example]').forEach((chip) => {
  chip.addEventListener('click', () => {
    const ex = JSON.parse(chip.dataset.example);
    const month = parseInt(ex.date.split('-')[1], 10);
    document.getElementById('month').value = month;
    Object.entries(ex.features).forEach(([key, value]) => {
      const slider = document.getElementById('f-' + key);
      if (!slider) return; // month_sin/cos have no slider
      // Clamp into the slider's range so the thumb stays valid.
      const v = Math.min(Math.max(value, parseFloat(slider.min)), parseFloat(slider.max));
      slider.value = v;
      const badge = document.getElementById('v-' + key);
      if (badge) badge.textContent = slider.value;
    });
  });
});

function collectValues() {
  const values = {};
  document.querySelectorAll('input[type="range"]').forEach((s) => {
    values[s.dataset.key] = parseFloat(s.value);
  });
  return { month: parseInt(document.getElementById('month').value, 10), values };
}

async function predict() {
  const btn = document.getElementById('predictBtn');
  btn.textContent = 'Scoring…';
  btn.disabled = true;
  try {
    const res = await fetch('/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(collectValues()),
    });
    const data = await res.json();
    if (data.error) { alert(data.error); return; }
    render(data);
  } catch (e) {
    alert('Prediction failed: ' + e.message);
  } finally {
    btn.textContent = 'Predict flood risk';
    btn.disabled = false;
  }
}

function render(d) {
  document.getElementById('resultEmpty').style.display = 'none';
  document.getElementById('resultBody').style.display = 'block';

  const ring = document.getElementById('ring');
  ring.style.setProperty('--p', d.percent);
  ring.classList.toggle('flood', d.is_flood);

  document.getElementById('pct').textContent = d.percent + '%';

  const pill = document.getElementById('pill');
  pill.className = 'pill ' + (d.is_flood ? 'flood' : 'safe');
  document.getElementById('pillText').textContent = d.label;

  const list = document.getElementById('driverList');
  list.innerHTML = '';
  d.drivers.forEach((dr) => {
    const row = document.createElement('div');
    row.className = 'driver';
    const arrow = dr.direction === 'up' ? '▲ raises' : '▼ lowers';
    row.innerHTML =
      `<span class="d-name">${dr.label}</span>` +
      `<span><span class="d-val">${dr.value}</span> ` +
      `<span class="arrow ${dr.direction}">${arrow}</span></span>`;
    list.appendChild(row);
  });

  document.getElementById('latency').textContent = d.latency_ms + ' ms';
}

document.getElementById('predictBtn').addEventListener('click', predict);

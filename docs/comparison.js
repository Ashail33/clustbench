/* Pair algorithms only on shared observations, then give each configuration one vote. */
function pairedComparison(rows, left, right, metric) {
  const relevant = rows.filter(r => (r.algo === left || r.algo === right) &&
    Number.isFinite(r[metric]));
  const output = [];
  for (const [family, group] of groupBy(relevant, "dataset_id")) {
    const blocks = comparisonBlocks(group, [left, right], metric);
    if (!blocks.length) continue;
    const a = mean(blocks.map(b => b[0].value));
    const b = mean(blocks.map(b => b[1].value));
    output.push({ family, count: blocks.length, a, b, delta: a - b });
  }
  return output.sort((a, b) => Math.abs(b.delta) - Math.abs(a.delta));
}

function renderComparison(rows, manifest) {
  const select = id => document.getElementById(id);
  const names = Object.keys(manifest.coverage || {});
  const roster = names.length ? names.sort() : [...new Set(rows.map(r => r.algo))].sort();
  const left = select("compare-a"), right = select("compare-b"), metric = select("compare-metric");
  for (const a of roster) {
    left.add(new Option(a, a));
    right.add(new Option(a, a));
  }
  left.value = roster.includes("learned_router_v3") ? "learned_router_v3" : roster[0];
  right.value = roster.includes("lmm") ? "lmm" : roster.find(a => a !== left.value);
  for (const [m] of RANK_METRICS) metric.add(new Option(RANK_METRIC_LABELS[m], m));
  function update() {
    const higher = RANK_METRICS.find(([m]) => m === metric.value)[1];
    const data = left.value === right.value ? [] : pairedComparison(rows, left.value, right.value, metric.value);
    const table = select("compare-body");
    table.replaceChildren();
    select("compare-left").textContent = left.value;
    select("compare-right").textContent = right.value;
    const max = Math.max(...data.map(r => Math.abs(r.delta)), 1e-12);
    let wins = 0, losses = 0;
    for (const row of data) {
      const tr = table.insertRow();
      const direction = Math.abs(row.delta) < 1e-12 ? 0 : Math.sign(row.delta) * (higher ? 1 : -1);
      if (direction > 0) wins++;
      if (direction < 0) losses++;
      tr.insertCell().textContent = row.family;
      for (const value of [row.count, row.a, row.b, row.delta]) {
        const cell = tr.insertCell();
        cell.className = "num";
        cell.textContent = value.toLocaleString("en", {maximumSignificantDigits: 5});
      }
      const cell = tr.insertCell();
      const color = direction > 0 ? "#70dec8" : "#f6b77c";
      const percent = 100 * Math.abs(row.delta) / max;
      cell.style.background = 'linear-gradient(90deg, ' + color + '35 ' + percent + '%, transparent 0)';
      cell.textContent = direction === 0 ? "Tie" : direction > 0 ? left.value : right.value;
    }
    select("compare-count").textContent = data.length ?
      left.value + " leads on " + wins + " families, " + right.value + " on " + losses +
      ". Ties " + (data.length - wins - losses) + ". " + data.reduce((s,r) => s+r.count,0) + " matched configurations." :
      left.value === right.value ? "Choose two different algorithms." : "No shared observations for this metric.";
    select("export-pairs").disabled = !data.length;
    select("export-pairs").onclick = () => {
      const csv = [[...select("compare-table").tHead.rows[0].cells].slice(0,5).map(c => c.textContent),
        ...data.map(r => [r.family, r.count, r.a, r.b, r.delta])].map(row => row.map(v => {
          const s = typeof v === "string" && /^[=+@-]/.test(v) ? "'" + v : String(v);
          return '"' + s.replaceAll('"', '""') + '"';
        }).join(",")).join("\r\n");
      const link = document.createElement("a");
      link.href = URL.createObjectURL(new Blob([csv], {type:"text/csv"}));
      link.download = "clustbench-" + metric.value + ".csv";
      link.click();
      setTimeout(() => URL.revokeObjectURL(link.href), 1000);
    };
  }
  for (const el of [left, right, metric]) el.addEventListener("change", update);
  update();
}

const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

const html = fs.readFileSync('docs/index.html', 'utf8');
for (const [, js] of html.matchAll(/<script>([\s\S]*?)<\/script>/g)) new vm.Script(js);
const context = {};
vm.runInNewContext(html.slice(html.indexOf('function mean('), html.indexOf('function barChart(')), context);

test('both rank views match duplicate means, task identity and tie correction', () => {
  const rows = [[1, 'A', 1], [1, 'A', 0], [1, 'B', .5], [1, 'C', 0],
                [2, 'A', 1], [2, 'B', .5], [2, 'C', 0], [3, 'C', 1]]
    .map(([outlier_extremity, algo, ari]) => ({outlier_extremity, algo, ari}));
  const output = context.computeRankTests(rows).ari;
  assert.equal(output.friedman.n_tasks, 2);
  assert.ok(Math.abs(output.friedman.statistic - 26 / 7) < 1e-10);
  assert.ok(Math.abs(output.friedman.p_value - Math.exp(-13 / 7)) < 1e-10);
  assert.equal(output.average_ranks[0].rank, 1.25);
  assert.equal(context.computeDetailedRanks(rows, 'ari', true).ordering[0].rank, 1.25);
});

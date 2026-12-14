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

test('matched seeds form one configuration and absent algorithms block comparisons', () => {
  const rows = [1, 2, 3].flatMap(seed => ['a', 'b', 'c'].map((algo, ari) =>
    ({dataset_id: 'moons', seed, algo, ari})));
  assert.equal(context.computeRankTests(rows).ari.n_configurations, 1);
  assert.equal(context.computeRankTests(rows, ['a', 'b', 'c', 'd']).ari.n_configurations, 0);
});

test('all bundled dashboard ranks and Friedman statistics agree with Python', () => {
  const summary = require('../docs/data/summary.json');
  const results = require('../docs/data/results.json');
  for (const [metric, actual] of Object.entries(context.computeRankTests(results))) {
    const expected = summary[metric];
    assert.equal(actual.n_configurations, expected.n_configurations, metric);
    const ranks = new Map(expected.average_ranks.map(r => [r.algo, r.rank]));
    assert.equal(actual.average_ranks.length, ranks.size);
    for (const r of actual.average_ranks) assert.equal(r.rank, ranks.get(r.algo), metric);
    assert.ok(Math.abs(actual.friedman.statistic - expected.friedman.statistic) < 1e-8, metric);
  }
});

vm.runInContext(fs.readFileSync('docs/comparison.js', 'utf8'), context);
test('head-to-head comparisons use matched seeds and handle missing metrics', () => {
  const rows = [[1,'a',.4],[1,'b',.2],[2,'a',1],[2,'b',null],[3,'b',.8]]
    .map(([seed, algo, ari]) => ({seed, algo, ari, dataset_id: 'blobs'}));
  const result = context.pairedComparison(rows, 'a', 'b', 'ari');
  assert.equal(result.length, 1);
  assert.equal(result[0].delta, .2);
  assert.equal(context.pairedComparison(rows, 'a', 'c', 'ari').length, 0);
});

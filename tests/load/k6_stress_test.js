// Grafana k6 spike/stress test: 50 -> 500 -> 1000 VUs of concurrent multi-hop Graph RAG queries.
//   k6 run -e BASE_URL=https://<your-azure-endpoint> tests/load/k6_stress_test.js
// Thresholds mirror the spec: P95 < 2500 ms, error rate < 1 %. Circuit-breaker activation is
// reported (not asserted) from /health and /metrics in teardown, because whether it trips depends
// on the deployment. NOTE: this script has NOT been executed by the author (k6 was not installed).
import http from 'k6/http';
import { check, sleep } from 'k6';
import { Counter, Rate } from 'k6/metrics';

const BASE = __ENV.BASE_URL || 'http://localhost:8000';
const QUERIES = [
  'Is there an interaction risk between clarithromycin and simvastatin?',
  'Does fluconazole affect warfarin metabolism?',
  'Which prior authorization policy covers metformin and what diagnosis must be documented?',
  'How should metformin be dosed for a patient with chronic kidney disease stage 3?',
  'If a patient takes clarithromycin and simvastatin what muscle toxicity risk arises?',
  'What step therapy does the prior authorization policy for atorvastatin require?',
  'Is there an enzyme-mediated interaction between clarithromycin and apixaban and which policy governs apixaban?',
  'What does the HIPAA Privacy Rule require before secondary use of PHI?',
];
const circuitOpen = new Counter('circuit_open_responses');
const degraded = new Rate('degraded_answers');

export const options = {
  stages: [
    { duration: '1m', target: 50 }, { duration: '2m', target: 500 },
    { duration: '2m', target: 1000 }, { duration: '2m', target: 1000 }, { duration: '1m', target: 0 },
  ],
  thresholds: {
    http_req_duration: ['p(95)<2500'],
    http_req_failed: ['rate<0.01'],
    'http_req_duration{cache:hit}': ['p(95)<400'],
  },
};

export default function () {
  // 70 % repeated questions (semantic-cache hits), 30 % unique variants (cache misses)
  const unique = Math.random() < 0.3;
  const base = QUERIES[Math.floor(Math.random() * QUERIES.length)];
  const query = unique ? `${base} (case ${__VU}-${__ITER})` : base;
  const res = http.post(`${BASE}/query`, JSON.stringify({ query, tenant_id: 'hospital-a' }),
    { headers: { 'Content-Type': 'application/json' }, tags: { cache: unique ? 'miss' : 'hit' } });
  if (res.status === 503) circuitOpen.add(1);
  const ok = check(res, {
    'status 200': (r) => r.status === 200,
    'has citations': (r) => r.status !== 200 || r.json('citations').length > 0,
  });
  if (res.status === 200) degraded.add(res.json('status') === 'degraded');
  sleep(0.2 + Math.random() * 0.3);
  return ok;
}

export function teardown() {
  const h = http.get(`${BASE}/health`).json();
  const m = http.get(`${BASE}/metrics`).json();
  console.log(`SRE state after run: circuit=${h.sre.circuit} route=${h.sre.route} hop_cap=${h.sre.hop_cap} (${h.sre.hop_cap_reason})`);
  console.log(`incidents raised: ${m.summary.incidents}; cache hit ratio: ${m.cache.hit_ratio}; token reduction %: ${m.summary.token_reduction_pct}`);
}

export function handleSummary(data) {
  const m = data.metrics, v = (n, k) => (m[n] && m[n].values[k] !== undefined ? m[n].values[k] : NaN);
  const th = Object.entries(m).filter(([, x]) => x.thresholds).flatMap(([n, x]) =>
    Object.entries(x.thresholds).map(([t, r]) => `  ${r.ok ? 'PASS' : 'FAIL'}  ${n}  ${t}`));
  const text = [`requests=${v('http_reqs', 'count')}  p95=${v('http_req_duration', 'p(95)').toFixed(0)}ms  ` +
    `failed=${(100 * v('http_req_failed', 'rate')).toFixed(2)}%  503(circuit_open)=${v('circuit_open_responses', 'count') || 0}  ` +
    `degraded=${(100 * (v('degraded_answers', 'rate') || 0)).toFixed(1)}%`, ...th, ''].join('\n');
  return { stdout: text, 'tests/load/results/k6_summary.json': JSON.stringify(data, null, 2) };
}

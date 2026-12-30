import assert from 'node:assert/strict';
import { museOrder } from './muse-order.mjs';

const opts = { provider: 'strata-local~s0', model: 'glimmer-gsq-rco-iq3_s' };
const msg = (kind, role = 'user') => Object.freeze({ role, source: { kind }, content: [{ type: 'text', text: kind }] });
const sys = msg('system', 'system'), question = msg('user'), runtime = msg('runtime-context');
const skills = msg('skill-catalog'), clock = msg('time-context'), reply = msg('assistant', 'assistant');
const followup = msg('user'), tool = msg('tool', 'tool');
const original = Object.freeze([sys, question, runtime, skills, clock, reply, followup, clock]);
const ordered = museOrder(opts, original);
assert.deepEqual(ordered, [sys, runtime, skills, clock, question, reply, clock, followup]);
assert.equal(ordered.at(-1), followup);
assert.equal(original[1], question);
assert.equal(museOrder(opts, ordered), ordered);
assert.equal(museOrder({ ...opts, provider: 'remote' }, original), original);
assert.equal(museOrder({ ...opts, model: 'qwen' }, original), original);
for (const messages of [[question, tool, clock], [question, reply, clock],
    [question, msg('unknown'), skills], [question, msg('user')], [question, { role: 'user', content: 'Time sampled while preparing turn 1' }]]) {
  assert.equal(museOrder(opts, messages), messages);
}
console.log('Muse message order OK');

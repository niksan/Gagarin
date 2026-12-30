// The desktop harness appends runtime, tool catalog and clock snapshots with
// role=user. Keep them available as context, with the human question last.
// Operate on a copy for the local Muse request only, before role provenance
// disappears in the OpenAI transport. Never classify messages by their text.
const snapshots = new Set(['runtime-context', 'skill-catalog', 'time-context']);

export function museOrder(options, messages) {
  if (!String(options.provider ?? '').startsWith('strata-local') ||
      !/^(?:muse-glimmer|glimmer-)/i.test(String(options.model ?? ''))) return messages;
  let result;
  for (let i = 0; i < messages.length; i++) {
    const m = messages[i];
    if (m.role !== 'user' || m.source?.kind !== 'user') continue;
    let end = i + 1;
    while (end < messages.length && messages[end].role === 'user' &&
           snapshots.has(messages[end].source?.kind)) end++;
    if (end === i + 1) continue;
    result ??= messages.slice();
    for (let j = i; j < end - 1; j++) result[j] = messages[j + 1];
    result[end - 1] = m;
    i = end - 1;
  }
  return result ?? messages;
}

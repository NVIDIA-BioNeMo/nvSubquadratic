// Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
const test = require('node:test');
const assert = require('node:assert/strict');
const { prepare, handleRequest, finish } = require('./gpu-checks.cjs');

const HEAD = 'a'.repeat(40);
const BASE = 'b'.repeat(40);
const MERGE = 'c'.repeat(40);
const OTHER = 'd'.repeat(40);

function fixture() {
  const context = {
    repo: { owner: 'NVIDIA-BioNeMo', repo: 'nvSubquadratic' },
    ref: 'refs/heads/main', eventName: 'workflow_dispatch', sha: BASE,
    serverUrl: 'https://github.com', runId: 42,
    actor: 'farhadrgh',
    payload: { inputs: { pr_number: '156', expected_sha: HEAD } },
  };
  const state = {
    pull: {
      number: 156, state: 'open', mergeable: true, merge_commit_sha: MERGE,
      head: { sha: HEAD },
      base: { ref: 'main', sha: BASE, repo: { full_name: 'NVIDIA-BioNeMo/nvSubquadratic' } },
    },
    merge: { sha: MERGE, parents: [{ sha: BASE }, { sha: HEAD }] },
    creates: [], updates: [], failures: [], outputs: {}, calls: 0,
    permission: 'write',
    reactions: [], reactionsCreated: [], reactionsDeleted: [], warnings: [],
  };
  state.check = {
    id: 7, name: 'gpu-tests', head_sha: HEAD, app: { id: 15368 },
    external_id: `gpu-pr:42:156:${HEAD}:${MERGE}`,
  };
  const github = { rest: {
    pulls: { get: async () => {
      state.calls++;
      if (state.getPull) return { data: await state.getPull() };
      return { data: state.pull };
    } },
    repos: { getCollaboratorPermissionLevel: async () => ({ data: { permission: state.permission } }),
      getCommit: async request => {
      assert.equal(request.ref, MERGE);
      return { data: state.merge };
    } },
    issues: { getComment: async () => {
      if (state.commentError) throw new Error('Comment unavailable');
      return { data: state.comment };
    } },
    reactions: {
      listForIssueComment: async request => {
        assert.equal(request.comment_id, 100);
        if (state.reactionError === 'list') throw Object.assign(new Error('Unavailable'), { status: 503 });
        return { data: state.reactions };
      },
      createForIssueComment: async request => {
        if (state.reactionError === 'create') throw new Error('Unavailable');
        state.reactionsCreated.push(request);
        state.reactions.push({ id: 1000 + state.reactionsCreated.length, content: request.content,
          user: { type: 'Bot', login: 'github-actions[bot]' } });
        return { data: state.reactions.at(-1) };
      },
      deleteForIssueComment: async request => {
        if (state.reactionError === 'delete') throw new Error('Unavailable');
        state.reactionsDeleted.push(request.reaction_id);
        state.reactions = state.reactions.filter(reaction => reaction.id !== request.reaction_id);
        return {};
      },
    },
    checks: {
      create: async request => { state.creates.push(request); return { data: state.check }; },
      get: async request => { assert.equal(request.check_run_id, 7); return { data: state.check }; },
      update: async request => { state.updates.push(request); return { data: request }; },
    },
  } };
  github.paginate = async (method, request) => {
    assert.equal(method, github.rest.reactions.listForIssueComment);
    assert.equal(request.per_page, 100);
    return (await method(request)).data;
  };
  const core = {
    setOutput: (name, value) => { state.outputs[name] = String(value); },
    setFailed: message => { state.failures.push(message); },
    warning: message => { state.warnings.push(message); },
  };
  return {
    github, context, core, state, sleep: async () => {}, triggeringActor: context.actor,
    target: { pr_number: '156', head_sha: HEAD, base_sha: BASE, test_sha: MERGE, check_id: '7' },
  };
}

function commentFixture(body = `/gpu-test ${HEAD}`) {
  const f = fixture();
  f.context.eventName = 'issue_comment';
  f.context.payload = {
    action: 'created',
    issue: { number: 156, pull_request: { url: 'https://api.github.com/repos/NVIDIA-BioNeMo/nvSubquadratic/pulls/156' } },
    comment: { id: 100, body, user: { id: 13050245, login: 'farhadrgh', type: 'User' } },
  };
  f.state.comment = structuredClone(f.context.payload.comment);
  return f;
}

test('acknowledges an accepted command on its original comment after validation', async () => {
  const f = commentFixture();
  const target = await handleRequest(f);
  assert.equal(target.head_sha, HEAD);
  assert.equal(f.state.creates.length, 1);
  assert.deepEqual(f.state.reactionsCreated.map(r => [r.comment_id, r.content]), [[100, '+1']]);
});

for (const [name, change, message] of [
  ['malformed command', f => { f.context.payload.comment.body = '/gpu-test abc123'; }, /Usage:/],
  ['stale SHA', f => { f.state.pull.head.sha = OTHER; }, /head changed/],
  ['revoked write access', f => { f.state.permission = 'read'; }, /write access/],
]) {
  test(`rejects and negatively acknowledges ${name} without scheduling GPU work`, async () => {
    const f = commentFixture();
    change(f);
    await assert.rejects(handleRequest(f), message);
    assert.equal(f.state.creates.length, 0);
    assert.equal(f.state.outputs.mode, undefined);
    assert.deepEqual(f.state.reactionsCreated.map(r => r.content), ['-1']);
  });
}

for (const body of ['Looks good', `> /gpu-test ${HEAD}`]) {
  test(`does not react to ordinary discussion: ${body}`, async () => {
    const f = commentFixture(body);
    await handleRequest(f);
    assert.equal(f.state.reactionsCreated.length, 0);
  });
}

test('manual PR dispatch has no comment reaction', async () => {
  const f = fixture();
  await handleRequest(f);
  assert.equal(f.state.outputs.mode, 'pr');
  assert.equal(f.state.reactionsCreated.length, 0);
});

test('an issue command has no comment reaction or GPU work', async () => {
  const f = commentFixture();
  delete f.context.payload.issue.pull_request;
  await handleRequest(f);
  assert.equal(f.state.outputs.mode, 'ignored');
  assert.equal(f.state.reactionsCreated.length, 0);
});

test('replaces only the Actions bot opposite status and preserves all human/other-bot reactions', async () => {
  const f = commentFixture();
  f.state.reactions = [
    { id: 1, content: '-1', user: { type: 'Bot', login: 'github-actions[bot]' } },
    { id: 2, content: '-1', user: { type: 'User', login: 'reviewer' } },
    { id: 3, content: '+1', user: { type: 'User', login: 'reviewer' } },
    { id: 4, content: '-1', user: { type: 'Bot', login: 'other[bot]' } },
    { id: 5, content: 'heart', user: { type: 'Bot', login: 'github-actions[bot]' } },
  ];
  await handleRequest(f);
  assert.deepEqual(f.state.reactionsDeleted, [1]);
  assert.deepEqual(f.state.reactionsCreated.map(r => r.content), ['+1']);
  assert.ok([2, 3, 4, 5].every(id => f.state.reactions.some(r => r.id === id)));
});

test('repeated acceptance does not add duplicate reactions', async () => {
  const f = commentFixture();
  await handleRequest(f);
  await handleRequest(f);
  assert.equal(f.state.reactionsCreated.length, 1);
  assert.equal(f.state.reactionsDeleted.length, 0);
});

test('a rejected rerun replaces a previous bot acceptance', async () => {
  const f = commentFixture();
  await handleRequest(f);
  f.state.pull.head.sha = OTHER;
  await assert.rejects(handleRequest(f), /head changed/);
  assert.deepEqual(f.state.reactionsDeleted, [1001]);
  assert.deepEqual(f.state.reactions.map(r => r.content), ['-1']);
});

for (const stage of ['list', 'create', 'delete']) {
  test(`reaction ${stage} failure does not change an accepted request`, async () => {
    const f = commentFixture();
    f.state.reactions = [{ id: 1, content: '-1', user: { type: 'Bot', login: 'github-actions[bot]' } }];
    f.state.reactionError = stage;
    const target = await handleRequest(f);
    assert.equal(target.mode, 'pr');
    assert.equal(f.state.outputs.head_sha, HEAD);
    assert.equal(f.state.warnings.length, 1);
    assert.equal(f.state.failures.length, 0);
  });
}

test('reaction delivery failure cannot hide a rejected command', async () => {
  const f = commentFixture('/gpu-test abc123');
  f.state.reactionError = 'list';
  await assert.rejects(handleRequest(f), /Usage:/);
  assert.equal(f.state.warnings.length, 1);
  assert.equal(f.state.creates.length, 0);
  assert.equal(f.state.outputs.mode, undefined);
});

for (const gpuResult of ['success', 'failure']) {
  test(`GPU ${gpuResult} is reported only through the check, without changing request reactions`, async () => {
    const f = fixture();
    await finish({ ...f, gpuResult });
    assert.equal(f.state.updates[0].conclusion, gpuResult);
    assert.deepEqual(f.state.reactionsCreated, []);
    assert.deepEqual(f.state.reactionsDeleted, []);
  });
}

test('a maintainer comment authorizes exactly the reviewed SHA on its PR', async () => {
  const f = commentFixture();
  await prepare(f);
  assert.equal(f.state.outputs.mode, 'pr');
  assert.equal(f.state.outputs.head_sha, HEAD);
  assert.equal(f.state.outputs.pr_number, '156');
  assert.equal(f.state.creates[0].head_sha, HEAD);
});

test('accepts surrounding whitespace and uppercase SHA without interpreting shell text', async () => {
  const f = commentFixture(`  /gpu-test\t${HEAD.toUpperCase()}\n`);
  await prepare(f);
  assert.equal(f.state.outputs.head_sha, HEAD);
});

for (const body of ['', 'Looks good', `> /gpu-test ${HEAD}`, `/gpu-tests ${HEAD}`,
  `\x60\x60\x60\n/gpu-test ${HEAD}\n\x60\x60\x60`]) {
  test(`ignores a non-command comment: ${JSON.stringify(body)}`, async () => {
    const f = commentFixture(body);
    await prepare(f);
    assert.deepEqual(f.state.outputs, { mode: 'ignored' });
    assert.equal(f.state.creates.length, 0);
  });
}

for (const body of ['/gpu-test', '/gpu-test abc123', `/gpu-test ${HEAD} extra`,
  `/gpu-test ${HEAD}\nmore text`, `/gpu-test ${HEAD}; echo bad`,
  `/gpu-test ${HEAD}\n/gpu-test ${HEAD}`]) {
  test(`rejects malformed authorization: ${JSON.stringify(body)}`, async () => {
    const f = commentFixture(body);
    await assert.rejects(prepare(f), /Usage:/);
    assert.equal(f.state.creates.length, 0);
  });
}

for (const [name, change] of Object.entries({
  'a regular issue': f => { delete f.context.payload.issue.pull_request; },
  'an edited comment event': f => { f.context.payload.action = 'edited'; },
})) {
  test(`does not schedule GPU or main regression from ${name}`, async () => {
    const f = commentFixture();
    change(f);
    await prepare(f);
    assert.deepEqual(f.state.outputs, { mode: 'ignored' });
    assert.equal(f.state.creates.length, 0);
  });
}

for (const [name, change] of Object.entries({
  'a bot comment': f => { f.context.payload.comment.user.type = 'Bot'; },
  'a mismatched event actor': f => { f.context.actor = 'someone-else'; },
  'a rerun by another reviewer': f => { f.triggeringActor = 'someone-else'; },
  'read-only access': f => { f.state.permission = 'read'; },
  'revoked access': f => { f.state.permission = 'none'; },
  'a comment edited while queued': f => { f.state.comment.body = `/gpu-test ${OTHER}`; },
  'a changed comment author': f => { f.state.comment.user.id = 123; },
  'a deleted or unavailable comment': f => { f.state.commentError = true; },
  'a stale reviewed SHA': f => { f.state.pull.head.sha = OTHER; },
})) {
  test(`rejects comment authorization with ${name}`, async () => {
    const f = commentFixture();
    change(f);
    await assert.rejects(prepare(f));
    assert.equal(f.state.creates.length, 0);
    assert.equal(f.state.outputs.mode, undefined);
  });
}

test('a reviewed fork PR tests its verified merge and publishes on its head SHA', async () => {
  const f = fixture();
  f.state.pull.head.repo = { full_name: 'contributor/fork' };
  await prepare(f);
  assert.equal(f.state.outputs.test_sha, MERGE);
  assert.equal(f.state.outputs.head_sha, HEAD);
  assert.equal(f.state.outputs.base_sha, BASE);
  assert.equal(f.state.outputs.mode, 'pr');
  assert.equal(f.state.outputs.check_id, '7');
  assert.equal(f.state.creates[0].head_sha, HEAD);
  assert.equal(f.state.creates[0].status, 'in_progress');
  await finish({ ...f, gpuResult: 'success' });
  assert.equal(f.state.updates[0].conclusion, 'success');
  assert.deepEqual(f.state.failures, []);
});

for (const eventName of ['push', 'schedule', 'workflow_dispatch']) {
  test(`${eventName} without PR inputs tests the event's main revision without a synthetic PR check`, async () => {
    const f = fixture();
    f.context.eventName = eventName;
    f.context.payload = {};
    await prepare(f);
    assert.deepEqual(f.state.outputs, { mode: 'main', test_sha: BASE });
    assert.equal(f.state.creates.length, 0);
    assert.equal(f.state.calls, 0);
  });
}

const invalid = {
  'non-main dispatch': f => { f.context.ref = 'refs/heads/topic'; },
  'pull_request event': f => { f.context.eventName = 'pull_request'; },
  'missing reviewed SHA': f => { delete f.context.payload.inputs.expected_sha; },
  'missing PR number': f => { delete f.context.payload.inputs.pr_number; },
  'abbreviated SHA': f => { f.context.payload.inputs.expected_sha = 'abc123'; },
  'non-numeric PR': f => { f.context.payload.inputs.pr_number = '156; echo injected'; },
  'unsafe PR integer': f => { f.context.payload.inputs.pr_number = '999999999999999999'; },
  'PR inputs on a push': f => { f.context.eventName = 'push'; },
  'PR changed since review': f => { f.state.pull.head.sha = OTHER; },
  'closed PR': f => { f.state.pull.state = 'closed'; },
  'different target branch': f => { f.state.pull.base.ref = 'release'; },
  'different base repository': f => { f.state.pull.base.repo.full_name = 'attacker/repo'; },
  'merge conflict': f => { f.state.pull.mergeable = false; },
  'merge computation never finishes': f => { f.state.pull.mergeable = null; },
  'missing merge SHA': f => { f.state.pull.merge_commit_sha = null; },
  'wrong merge head parent': f => { f.state.merge.parents[1].sha = OTHER; },
  'wrong merge base parent': f => { f.state.merge.parents[0].sha = OTHER; },
  'unexpected merge parent count': f => { f.state.merge.parents.pop(); },
};
for (const [name, change] of Object.entries(invalid)) {
  test(`rejects ${name} before creating a check or scheduling GPU work`, async () => {
    const f = fixture();
    change(f);
    await assert.rejects(prepare(f));
    assert.equal(f.state.creates.length, 0);
    assert.equal(f.state.outputs.mode, undefined);
  });
}

test('retries pending mergeability, revalidating the reviewed SHA each time', async () => {
  const f = fixture();
  f.state.getPull = () => ({ ...f.state.pull, mergeable: f.state.calls === 1 ? null : true });
  await prepare(f);
  assert.equal(f.state.calls, 2);
  assert.equal(f.state.outputs.test_sha, MERGE);
});

test('rejects a head update while GitHub computes mergeability', async () => {
  const f = fixture();
  f.state.getPull = () => ({
    ...f.state.pull, mergeable: f.state.calls === 1 ? null : true,
    head: { sha: f.state.calls === 1 ? HEAD : OTHER },
  });
  await assert.rejects(prepare(f), /head changed/);
  assert.equal(f.state.creates.length, 0);
});

for (const [gpuResult, conclusion] of [
  ['success', 'success'], ['failure', 'failure'], ['cancelled', 'cancelled'],
  ['skipped', 'failure'], ['timed_out', 'failure'], ['', 'failure'],
]) {
  test(`reports GPU result '${gpuResult}' as '${conclusion}'`, async () => {
    const f = fixture();
    await finish({ ...f, gpuResult });
    assert.equal(f.state.updates[0].conclusion, conclusion);
    assert.equal(f.state.failures.length, conclusion === 'success' ? 0 : 1);
  });
}

for (const [name, change] of Object.entries({
  'new PR commit': f => { f.state.pull.head.sha = OTHER; },
  'new main commit': f => { f.state.pull.base.sha = OTHER; },
  'closed PR': f => { f.state.pull.state = 'closed'; },
  'unavailable PR API': f => { f.state.getPull = () => { throw new Error('API unavailable'); }; },
})) {
  test(`fails closed despite successful GPU execution after ${name}`, async () => {
    const f = fixture();
    change(f);
    await finish({ ...f, gpuResult: 'success' });
    assert.equal(f.state.updates[0].conclusion, 'failure');
    assert.equal(f.state.failures.length, 1);
  });
}

for (const [name, change] of Object.entries({
  'another run': f => { f.state.check.external_id = 'another-run'; },
  'another head': f => { f.state.check.head_sha = OTHER; },
  'another check name': f => { f.state.check.name = 'lint'; },
  'another app': f => { f.state.check.app.id = 123; },
  'malformed target': f => { f.target.test_sha = 'main'; },
  'unsafe check ID': f => { f.target.check_id = '999999999999999999'; },
})) {
  test(`cannot overwrite a check bound to ${name}`, async () => {
    const f = fixture();
    change(f);
    await assert.rejects(finish({ ...f, gpuResult: 'success' }));
    assert.equal(f.state.updates.length, 0);
  });
}

test('workflow cancellation cannot pass a completed GPU job', async () => {
  const f = fixture();
  await finish({ ...f, gpuResult: 'success', workflowCancelled: true });
  assert.equal(f.state.updates[0].conclusion, 'cancelled');
  assert.equal(f.state.failures.length, 1);
});

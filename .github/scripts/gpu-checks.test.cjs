// Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
const test = require('node:test');
const assert = require('node:assert/strict');
const { prepare, handleRequest, finish } = require('./gpu-checks.cjs');

const HEAD = 'a'.repeat(40);
const BASE = 'b'.repeat(40);
const MERGE = 'c'.repeat(40);
const OTHER = 'd'.repeat(40);
const STATUS_CONTEXT = 'gpu-tests-reviewed';
const RUN_URL = 'https://github.com/NVIDIA-BioNeMo/nvSubquadratic/actions/runs/42';

function assertStatus({ description, ...request }, state) {
  assert.deepEqual(request, {
    owner: 'NVIDIA-BioNeMo', repo: 'nvSubquadratic', sha: HEAD,
    context: STATUS_CONTEXT, state, target_url: RUN_URL,
  });
  assert.ok(description && description.length <= 140);
}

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
    posts: [], failures: [], outputs: {}, calls: 0,
    statuses: [{ context: STATUS_CONTEXT, target_url: RUN_URL, state: 'pending',
      creator: { login: 'github-actions[bot]' } }],
    permission: 'write',
    reactions: [], reactionsCreated: [], reactionsDeleted: [], warnings: [],
  };
  const github = { rest: {
    pulls: { get: async () => {
      state.calls++;
      if (state.getPull) return { data: await state.getPull() };
      return { data: state.pull };
    } },
    repos: {
      getCollaboratorPermissionLevel: async () => ({ data: { permission: state.permission } }),
      getCommit: async request => {
        assert.equal(request.ref, MERGE);
        return { data: state.merge };
      },
      createCommitStatus: async request => {
        if (state.statusPostError) throw new Error('Status API unavailable');
        state.posts.push(request);
        const posted = { ...request, creator: { login: 'github-actions[bot]' } };
        state.statuses.unshift(posted);
        return { data: posted };
      },
      listCommitStatusesForRef: async () => {},
    },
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
  } };
  github.paginate = async (method, request) => {
    assert.equal(method, github.rest.reactions.listForIssueComment);
    assert.equal(request.per_page, 100);
    return (await method(request)).data;
  };
  github.paginate.iterator = async function* (method, request) {
    assert.equal(method, github.rest.repos.listCommitStatusesForRef);
    assert.deepEqual(request, { owner: 'NVIDIA-BioNeMo', repo: 'nvSubquadratic', ref: HEAD, per_page: 100 });
    for (let offset = 0; offset < state.statuses.length; offset += request.per_page) {
      yield { data: state.statuses.slice(offset, offset + request.per_page) };
    }
  };
  const core = {
    setOutput: (name, value) => { state.outputs[name] = String(value); },
    setFailed: message => { state.failures.push(message); },
    warning: message => { state.warnings.push(message); },
  };
  return {
    github, context, core, state, sleep: async () => {}, triggeringActor: context.actor,
    target: { pr_number: '156', head_sha: HEAD, base_sha: BASE, test_sha: MERGE },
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
  assert.equal(f.state.posts.length, 1);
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
    assert.equal(f.state.posts.length, 0);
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
  assert.equal(f.state.posts.length, 0);
  assert.equal(f.state.outputs.mode, undefined);
});

test('rejects the command when the pending status cannot be published', async () => {
  const f = commentFixture();
  f.state.statusPostError = true;
  await assert.rejects(handleRequest(f), /Status API unavailable/);
  assert.equal(f.state.outputs.mode, undefined);
  assert.deepEqual(f.state.reactionsCreated.map(r => r.content), ['-1']);
});

for (const gpuResult of ['success', 'failure']) {
  test(`GPU ${gpuResult} is reported in the commit status without changing request reactions`, async () => {
    const f = fixture();
    await finish({ ...f, gpuResult });
    assertStatus(f.state.posts[0], gpuResult);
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
  assertStatus(f.state.posts[0], 'pending');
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
    assert.equal(f.state.posts.length, 0);
  });
}

for (const body of ['/gpu-test', '/gpu-test abc123', `/gpu-test ${HEAD} extra`,
  `/gpu-test ${HEAD}\nmore text`, `/gpu-test ${HEAD}; echo bad`,
  `/gpu-test ${HEAD}\n/gpu-test ${HEAD}`]) {
  test(`rejects malformed authorization: ${JSON.stringify(body)}`, async () => {
    const f = commentFixture(body);
    await assert.rejects(prepare(f), /Usage:/);
    assert.equal(f.state.posts.length, 0);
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
    assert.equal(f.state.posts.length, 0);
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
    assert.equal(f.state.posts.length, 0);
    assert.equal(f.state.outputs.mode, undefined);
  });
}

test('a reviewed fork PR tests its verified merge and publishes on its head SHA', async () => {
  const f = fixture();
  f.state.pull.head.repo = { full_name: 'contributor/fork' };
  f.state.statuses = [];
  const target = await prepare(f);
  assert.deepEqual(f.state.outputs, { mode: 'pr', pr_number: '156', head_sha: HEAD,
    base_sha: BASE, test_sha: MERGE });
  assertStatus(f.state.posts[0], 'pending');
  await finish({ ...f, target, gpuResult: 'success' });
  assertStatus(f.state.posts[1], 'success');
  assert.deepEqual(f.state.failures, []);
});

for (const eventName of ['push', 'schedule', 'workflow_dispatch']) {
  test(`${eventName} without PR inputs tests the event's main revision without a PR status`, async () => {
    const f = fixture();
    f.context.eventName = eventName;
    f.context.payload = {};
    await prepare(f);
    assert.deepEqual(f.state.outputs, { mode: 'main', test_sha: BASE });
    assert.equal(f.state.posts.length, 0);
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
  test(`rejects ${name} before publishing a status or scheduling GPU work`, async () => {
    const f = fixture();
    change(f);
    await assert.rejects(prepare(f));
    assert.equal(f.state.posts.length, 0);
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
  assert.equal(f.state.posts.length, 0);
});

for (const [gpuResult, status] of [
  ['success', 'success'], ['failure', 'failure'], ['cancelled', 'error'],
  ['skipped', 'failure'], ['timed_out', 'failure'], ['', 'failure'],
]) {
  test(`reports GPU result '${gpuResult}' as '${status}'`, async () => {
    const f = fixture();
    await finish({ ...f, gpuResult });
    assertStatus(f.state.posts[0], status);
    assert.equal(f.state.failures.length, status === 'success' ? 0 : 1);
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
    assertStatus(f.state.posts[0], 'failure');
    assert.equal(f.state.failures.length, 1);
  });
}

for (const [name, change] of Object.entries({
  'missing prior status': f => { f.state.statuses = []; },
  'different context': f => { f.state.statuses[0].context = 'lint'; },
  'different creator': f => { f.state.statuses[0].creator.login = 'another[bot]'; },
  'malformed target': f => { f.target.test_sha = 'main'; },
  'unsafe PR integer': f => { f.target.pr_number = '999999999999999999'; },
})) {
  test(`cannot publish a terminal status with ${name}`, async () => {
    const f = fixture();
    change(f);
    await assert.rejects(finish({ ...f, gpuResult: 'success' }));
    assert.equal(f.state.posts.length, 0);
  });
}

test('finds the latest GPU status when other contexts fill the first page', async () => {
  const f = fixture();
  f.state.statuses.unshift(...Array.from({ length: 100 }, () => ({ context: 'other-ci' })));
  await finish({ ...f, gpuResult: 'success' });
  assertStatus(f.state.posts[0], 'success');
});

test('an earlier GPU run cannot replace a newer request on the same head', async () => {
  const f = fixture();
  f.state.statuses.unshift({ ...f.state.statuses[0], target_url: RUN_URL.replace(/42$/, '43') });
  await finish({ ...f, gpuResult: 'success' });
  assert.equal(f.state.posts.length, 0);
  assert.equal(f.state.warnings.length, 1);
});

test('retries from the same workflow run may replace its own previous result', async () => {
  const f = fixture();
  await finish({ ...f, gpuResult: 'failure' });
  await finish({ ...f, gpuResult: 'success' });
  assert.deepEqual(f.state.posts.map(request => request.state), ['failure', 'success']);
});

test('workflow cancellation cannot pass a completed GPU job', async () => {
  const f = fixture();
  await finish({ ...f, gpuResult: 'success', workflowCancelled: true });
  assertStatus(f.state.posts[0], 'error');
  assert.equal(f.state.failures.length, 1);
});

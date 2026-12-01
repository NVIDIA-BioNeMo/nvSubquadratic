// Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
// Control-plane code: run only from the trusted workflow revision, on hosted runners.
const STATUS_CONTEXT = 'gpu-tests-reviewed';
const SHA = /^[0-9a-f]{40}$/;

function repository(context) {
  return { owner: context.repo.owner, repo: context.repo.repo };
}

function runUrl(context) {
  return `${context.serverUrl}/${context.repo.owner}/${context.repo.repo}/actions/runs/${context.runId}`;
}

function publishStatus(github, context, sha, state, description) {
  return github.rest.repos.createCommitStatus({
    ...repository(context), sha, state, description,
    context: STATUS_CONTEXT,
    target_url: runUrl(context),
  });
}

function isCommandComment(context) {
  const { action, issue, comment } = context.payload;
  return context.eventName === 'issue_comment' && action === 'created' &&
    Boolean(issue?.pull_request) && /^\s*\/gpu-test(?:\s|$)/.test(String(comment?.body || ''));
}

async function reactToRequest({ github, context, core }, content) {
  if (!isCommandComment(context)) return;
  try {
    const request = { ...repository(context), comment_id: context.payload.comment.id };
    const reactions = await github.paginate(github.rest.reactions.listForIssueComment, {
      ...request, per_page: 100,
    });
    // Change only our acceptance/rejection indicator. Human reactions and
    // other bot reactions belong to their authors and must remain untouched.
    const own = reactions.filter(reaction => reaction.user?.type === 'Bot' &&
      reaction.user.login === 'github-actions[bot]' && ['+1', '-1'].includes(reaction.content));
    for (const reaction of own.filter(reaction => reaction.content !== content)) {
      await github.rest.reactions.deleteForIssueComment({ ...request, reaction_id: reaction.id });
    }
    if (!own.some(reaction => reaction.content === content)) {
      await github.rest.reactions.createForIssueComment({ ...request, content });
    }
  } catch (error) {
    // Notification availability must not alter authorization or test results.
    core.warning(`Could not update the command reaction (HTTP ${error.status || 'unknown'}). See the workflow logs/check for the authoritative result.`);
  }
}

function validatePull(pull, context, number, expectedSha) {
  const fullName = `${context.repo.owner}/${context.repo.repo}`.toLowerCase();
  if (pull.number !== number || pull.state !== 'open') {
    throw new Error('The requested pull request must be open.');
  }
  if (pull.base.ref !== 'main' || pull.base.repo.full_name.toLowerCase() !== fullName) {
    throw new Error('The pull request must target main in this repository.');
  }
  if (pull.head.sha !== expectedSha) {
    throw new Error('The PR head changed or does not match the reviewed SHA. Review it again.');
  }
}

async function commentInputs({ github, context, triggeringActor }) {
  const { issue, comment } = context.payload;
  if (!isCommandComment(context)) return null;
  const body = String(comment?.body || '');
  const match = body.trim().match(/^\/gpu-test[ \t]+([0-9a-fA-F]{40})$/);
  if (!match) throw new Error('Usage: /gpu-test FULL_REVIEWED_HEAD_SHA (40 hex characters, on its own line).');
  if (comment.user?.type !== 'User' || comment.user.login !== context.actor ||
      triggeringActor !== context.actor) {
    throw new Error('A human maintainer must post a fresh command; do not rerun another reviewer\'s comment.');
  }
  // The platform execution policy enforces the designated user allowlist.
  // Re-check current write access rather than trusting author_association.
  const repo = repository(context);
  const { data: access } = await github.rest.repos.getCollaboratorPermissionLevel({
    ...repo, username: comment.user.login,
  });
  if (!['admin', 'maintain', 'write'].includes(access.permission)) {
    throw new Error('The comment author must currently have repository write access.');
  }
  const { data: current } = await github.rest.issues.getComment({
    ...repo, comment_id: comment.id,
  });
  if (current.body !== body || current.user.id !== comment.user.id || current.user.type !== 'User') {
    throw new Error('The authorization comment changed; post a fresh command after review.');
  }
  return { pr_number: String(issue.number), expected_sha: match[1] };
}

async function prepare({ github, context, core, triggeringActor,
  sleep = ms => new Promise(resolve => setTimeout(resolve, ms)) }) {
  if (context.ref !== 'refs/heads/main' ||
      !['push', 'schedule', 'workflow_dispatch', 'issue_comment'].includes(context.eventName)) {
    throw new Error('GPU control must run from main via an allowed push, schedule, dispatch, or comment event.');
  }
  const inputs = context.eventName === 'issue_comment' ?
    await commentInputs({ github, context, triggeringActor }) : context.payload.inputs || {};
  if (inputs === null) {
    core.setOutput('mode', 'ignored');
    return { mode: 'ignored' };
  }
  const numberText = String(inputs.pr_number || '').trim();
  const expectedSha = String(inputs.expected_sha || '').trim().toLowerCase();
  if (!numberText && !expectedSha) {
    core.setOutput('mode', 'main');
    core.setOutput('test_sha', context.sha);
    return { mode: 'main' };
  }
  if (!['workflow_dispatch', 'issue_comment'].includes(context.eventName) || !/^[1-9][0-9]*$/.test(numberText) ||
      !Number.isSafeInteger(Number(numberText)) || !SHA.test(expectedSha)) {
    throw new Error('Manual PR tests require a positive PR number and its full reviewed 40-character SHA.');
  }
  const number = Number(numberText);
  const repo = repository(context);
  let pull;
  // GitHub computes mergeability asynchronously. Re-fetch on every retry so
  // a push during preparation cannot silently replace the reviewed revision.
  for (let attempt = 0; attempt < 5; attempt++) {
    ({ data: pull } = await github.rest.pulls.get({ ...repo, pull_number: number }));
    validatePull(pull, context, number, expectedSha);
    if (pull.mergeable !== null) break;
    if (attempt < 4) await sleep(2000);
  }
  if (pull.mergeable !== true || !SHA.test(pull.merge_commit_sha || '')) {
    throw new Error('GitHub must report a clean, available PR merge commit before GPU tests can run.');
  }
  const mergeSha = pull.merge_commit_sha;
  const baseSha = pull.base.sha;
  const { data: merge } = await github.rest.repos.getCommit({ ...repo, ref: mergeSha });
  if (merge.sha !== mergeSha || merge.parents.length !== 2 ||
      merge.parents[0].sha !== baseSha || merge.parents[1].sha !== expectedSha) {
    throw new Error('The PR merge commit does not contain exactly the reviewed head and current base.');
  }
  await publishStatus(github, context, expectedSha, 'pending', 'Reviewed GPU tests queued or running');
  const target = {
    mode: 'pr', pr_number: number, head_sha: expectedSha,
    base_sha: baseSha, test_sha: mergeSha,
  };
  for (const [name, value] of Object.entries(target)) core.setOutput(name, value);
  return target;
}

async function handleRequest(args) {
  let target;
  try {
    target = await prepare(args);
  } catch (error) {
    await reactToRequest(args, '-1');
    throw error;
  }
  if (target.mode === 'pr') await reactToRequest(args, '+1');
  return target;
}

async function finish({ github, context, core, target, gpuResult, workflowCancelled = false }) {
  const repo = repository(context);
  const number = Number(target.pr_number);
  if (!Number.isSafeInteger(number) || number < 1 ||
      !SHA.test(target.head_sha || '') || !SHA.test(target.base_sha || '') ||
      !SHA.test(target.test_sha || '')) {
    throw new Error('Missing or invalid trusted preparation outputs.');
  }

  // Statuses are append-only and returned newest first. The hosted writer jobs
  // share a concurrency group so a new request cannot write between this read
  // and the result write. The run URL also works for a retry of failed jobs.
  let latest;
  for await (const { data } of github.paginate.iterator(github.rest.repos.listCommitStatusesForRef, {
    ...repo, ref: target.head_sha, per_page: 100,
  })) {
    latest = data.find(status => status.context.toLowerCase() === STATUS_CONTEXT);
    if (latest) break;
  }
  if (latest?.creator?.login !== 'github-actions[bot]') {
    throw new Error('The reviewed commit has no trusted GPU status to update.');
  }
  if (latest.target_url !== runUrl(context)) {
    core.warning('The latest GPU status belongs to another run. This result will not replace it.');
    return;
  }

  // Only GitHub's job result is used to determine whether the tests passed.
  const wasCancelled = workflowCancelled || gpuResult === 'cancelled';
  let state = wasCancelled ? 'error' : gpuResult === 'success' ? 'success' : 'failure';
  let description = wasCancelled ? 'Reviewed GPU tests cancelled' :
    state === 'success' ? 'Reviewed GPU tests passed' : 'Reviewed GPU tests did not pass';
  let summary = `GPU job: ${gpuResult}; workflow cancelled: ${workflowCancelled}. Reviewed head ${target.head_sha}; tested merge ${target.test_sha}; base ${target.base_sha}.`;
  try {
    const { data: pull } = await github.rest.pulls.get({ ...repo, pull_number: number });
    validatePull(pull, context, number, target.head_sha);
    if (pull.base.sha !== target.base_sha) throw new Error('The base branch changed.');
  } catch (error) {
    state = 'failure';
    description = 'GPU result is stale or could not be verified. Request a new run.';
    summary += ` Result cannot authorize the current PR: ${error.message} Request a new run after review.`;
  }
  await publishStatus(github, context, target.head_sha, state, description);
  if (state !== 'success') core.setFailed(summary);
}

module.exports = { prepare, handleRequest, finish };

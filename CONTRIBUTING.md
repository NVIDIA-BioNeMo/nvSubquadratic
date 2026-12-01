# Contribution rules

Thank you for your interest in contributing to nvSubquadratic. Here are guidelines for contributing:

## Reporting Bugs

1. Check if the bug has already been reported in the Issues section
1. If not, create a new issue with:
   - A clear and descriptive title
   - Steps to reproduce the bug
   - Expected behavior vs actual behavior
   - Your environment details (OS, Python version, package versions, GPU + CUDA version)
   - Any relevant error messages or logs

## Making Contributions

1. Fork the repository and create a new branch from `main`

1. Make your changes following our code style:

   - Add comments only where the *why* is non-obvious
   - Follow existing naming conventions
   - Add tests for new functionality

1. Before submitting a PR:

   - Run all tests locally
   - Update documentation if needed
   - Ensure pre-commit hooks pass (`pre-commit run --all-files`)
   - Add a clear commit message describing your changes
   - Sign off your commits per the Developer Certificate of Origin (see below)

1. Submit a Pull Request:

   - Reference any related issues
   - Describe what the PR does and why
   - List any breaking changes
   - Include before/after examples if relevant

1. The PR will be reviewed by maintainers who may request changes

## Code Review Process

- All submissions require review
- Maintainers will review PRs regularly
- Address review feedback promptly
- PRs must pass all automated checks (CI, license-header check, pre-commit hooks)

For questions, feel free to open a discussion in the repository.

## Maintainer-requested GPU checks

<!-- Temporary smoke-test PR for GPU comment authorization; close without merging. -->

Public PR events do not start Colossus GPU jobs. A maintainer allowed by the
repository's GPU execution policy must review the exact PR revision before
requesting execution on the self-hosted runner.

1. Update the PR against `main` if required by the branch ruleset, and review its
   code, Dockerfile, dependency changes, and tests for execution on Colossus.

1. Record the full 40-character PR head SHA that you reviewed. Post a **new
   top-level PR comment** containing only the following command, replacing the
   placeholder with that exact SHA:

   ```text
   /gpu-test FULL_REVIEWED_HEAD_SHA
   ```

   The commenter must be a human on the execution policy's allowlist and still
   have repository write access. The hosted controller re-fetches the comment
   and rejects it if it was edited or deleted while queued. Editing an old
   comment or posting an inline review comment does not start tests. Post a
   fresh command instead of rerunning another reviewer's comment event.

   After hosted validation, `github-actions[bot]` reacts to the command with
   **👍 accepted** or **👎 rejected**. A retry replaces only the bot's opposite
   acknowledgment; human reactions remain untouched. The symbols acknowledge
   the request, not the test result. Pass/fail remains in the required
   `gpu-tests` check. Rejection details are in **Actions → GPU tests**. A policy
   block before workflow execution cannot receive a reaction, and reaction API
   failures are logged without changing authorization or test results.

1. As a manual fallback, open **Actions → GPU tests → Run workflow**, select
   **main**, and enter the PR number and reviewed SHA. Both inputs are required
   for a PR run; leaving both empty runs the normal main regression.

1. Alternatively, use the CLI with the actual PR number and reviewed SHA:

   ```bash
   gh workflow run gpu-tests.yml --repo NVIDIA-BioNeMo/nvSubquadratic --ref main \
     -f pr_number=123 -f expected_sha=FULL_REVIEWED_HEAD_SHA
   ```

The hosted controller rejects a changed head, closed PR, wrong base branch, or
unavailable/conflicting merge. It verifies the parents of GitHub's merge commit
and tests that immutable merge revision. A separate hosted job publishes the
`gpu-tests` check on the reviewed PR head, using GitHub's GPU job result rather
than an artifact or success flag supplied by PR code. Changes to the head or
base during execution fail the check and require a new request. Cancellation,
skipped GPU execution, or test failure never produce a passing check. A run
that cannot publish a result remains blocking and needs investigation.

PR GPU jobs receive read-only repository/package permissions, no Codecov token,
and no registry-cache writes. Main push/nightly runs retain writable registry
caching and coverage upload. PR runs require two GPUs so distributed tests
cannot silently skip.

The controller and GPU action are loaded from the workflow's trusted revision
on `main`, separately from the PR source checkout. This workflow must first be
merged into `main` before comment commands, the new dispatch inputs, and the
controller can be used. Its active execution policy must allow `issue_comment`
as well as `workflow_dispatch`, `push`, and `schedule`; retain the designated
maintainer actor allowlist. Regular comments and commands on issues do not
schedule GPU work.
The existing required check remains enforced, so the initial rollout needs an
explicit maintainer-approved bootstrap; this PR does not bypass the ruleset.

Maintainer authorization does not isolate the runner. The policy's workflow
path restriction does not cover another workflow targeting the same runner.
Runner access restrictions and host isolation remain separate requirements.

## Developer Certificate of Origin

By contributing to nvSubquadratic, you agree to the Developer Certificate of Origin (DCO). The DCO is a lightweight way to certify that you wrote, or otherwise have the right to submit, the code you are contributing to the project. Here is the full text of the DCO, reformatted for readability:

> Developer Certificate of Origin
> Version 1.1
>
> Copyright (C) 2004, 2006 The Linux Foundation and its contributors.
>
> Everyone is permitted to copy and distribute verbatim copies of this
> license document, but changing it is not allowed.
>
> Developer's Certificate of Origin 1.1
>
> By making a contribution to this project, I certify that:
>
> (a) The contribution was created in whole or in part by me and I
> have the right to submit it under the open source license
> indicated in the file; or
>
> (b) The contribution is based upon previous work that, to the best
> of my knowledge, is covered under an appropriate open source
> license and I have the right under that license to submit that
> work with modifications, whether created in whole or in part
> by me, under the same open source license (unless I am
> permitted to submit under a different license), as indicated
> in the file; or
>
> (c) The contribution was provided directly to me by some other
> person who certified (a), (b) or (c) and I have not modified
> it.
>
> (d) I understand and agree that this project and the contribution
> are public and that a record of the contribution (including all
> personal information I submit with it, including my sign-off) is
> maintained indefinitely and may be redistributed consistent with
> this project or the open source license(s) involved.

Contributors sign-off that they adhere to these requirements by adding a `Signed-off-by` line to commit messages:

```
This is my commit message

Signed-off-by: Random J Developer <random@developer.example.org>
```

Git even has a `-s` command line option to append this automatically to your commit message:

```
$ git commit -s -m 'This is my commit message'
```

## Summary

<!-- What does this PR change and why? -->

## Environment setup

Create the conda environment (required to run tests):

```bash
bash setup_conda_env.sh
conda activate nvsubquadratic
```

## Test plan

- [ ] `pre-commit run --all-files` passes (`pre-commit install` if not yet set up).
- [ ] Existing tests pass (`pytest tests/`).
- [ ] New tests added, or explain why not needed:

## Documentation checklist

For every new or modified public symbol in `nvsubquadratic/` or `experiments/`:

- [ ] Every new **module** has a module-level docstring explaining what it contains and why.
- [ ] Every new **public class** has a class docstring covering purpose, math/motivation, and key attributes.
- [ ] Every new **public method / function** has `Args:` and `Returns:` blocks with tensor shapes where applicable.
- [ ] Math notation is consistent with the paper (or a comment explains any deviation).
- [ ] Docstrings containing backslashes use `r"""..."""` (required by ruff D301).
- [ ] If a new file was added, a row has been added to [`docs-tracker.md`](../docs-tracker.md) with status `[x]`.

> See [`CONVENTIONS.md`](../CONVENTIONS.md) for the full style guide.

## Review

CodeRabbit is configured for **on-request review only** — it does not comment
automatically. Ask for a first pass before requesting human review, so a
codeowner spends their time on design rather than on what a bot would have
caught:

- [ ] Requested an AI first pass by commenting `@coderabbitai review` on this PR
  (use `@coderabbitai full review` to re-review the whole diff rather than
  just the latest changes), and addressed or replied to its findings.
- [ ] Requested review from a [codeowner](CODEOWNERS).

A CodeRabbit review does **not** satisfy the branch ruleset: `main` requires one
approving review from a codeowner, and nobody can bypass it. Note also that
unresolved review threads block merge, so resolve or reply to each one.

### GPU test authorization (reviewers)

An authorized GPU maintainer must review the exact PR head before requesting
Colossus tests. Post a **new top-level PR comment** containing only:

```text
/gpu-test FULL_REVIEWED_HEAD_SHA
```

Replace the placeholder with the full 40-character head SHA you reviewed
(available from the PR's Commits tab or `gh pr view --json headRefOid`). The
commenter must be on the GPU execution policy's allowlist and have repository
write access. Editing an old comment does not start tests.

The bot reacts to that comment with **👍 accepted** or **👎 rejected** after
validation. These acknowledge the request only; pass/fail appears in the
required `gpu-tests` check. For rejection details or a missing reaction, check
**Actions → GPU tests**.

- [ ] Reviewed the latest head, including build/dependency/test changes, for GPU execution.
- [ ] Posted `/gpu-test` with that exact head SHA after review.
- [ ] Required `gpu-tests` passed for the latest PR head.

Request a new run after changes to the PR head or base. Manual **Actions → GPU
tests → Run workflow** remains available; see [maintainer GPU instructions](../CONTRIBUTING.md#maintainer-requested-gpu-checks).

Other useful CodeRabbit commands, as a PR comment:

| Command                          | Effect                                   |
| -------------------------------- | ---------------------------------------- |
| `@coderabbitai review`           | Incremental review of the latest changes |
| `@coderabbitai full review`      | Re-review the entire diff from scratch   |
| `@coderabbitai pause` / `resume` | Stop / restart reviews on this PR        |
| `@coderabbitai resolve`          | Resolve all CodeRabbit-authored threads  |
| `@coderabbitai help`             | Full command list                        |

> Repo-specific review guidance lives in [`.coderabbit.yaml`](../.coderabbit.yaml).
> If the bot gives advice that contradicts this repo's conventions, fix it there
> rather than repeating the correction on every PR.

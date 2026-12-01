# fio on AMD: the ROCm fork

[![AMD Nightly](https://img.shields.io/github/actions/workflow/status/ROCm/fio/amd-nightly.yml?branch=master-amd&label=nightly&style=flat-square)](https://github.com/ROCm/fio/actions/workflows/amd-nightly.yml)
[![Nightly results](https://img.shields.io/badge/nightly-results-informational?style=flat-square)](https://rocm.github.io/fio/)
[![Last commit](https://img.shields.io/github/last-commit/ROCm/fio/master-amd?label=last%20commit&style=flat-square)](https://github.com/ROCm/fio/commits/master-amd)

This repository is AMD's fork of [fio](https://github.com/axboe/fio), the
flexible I/O tester. You are reading the `master-amd` branch, which is
upstream fio plus the CI that AMD runs on this fork. AMD's changes to fio
itself, such as IO buffers in GPU memory for the io_uring ioengine, are not
on this branch: each lives on a `for-upstream/` branch until upstream takes
it.

fio itself is described in the [project README](../README.rst): what it is,
how to build it and how to use it. This page covers only what differs in the
fork: how its branches are laid out and how it stays in step with upstream.

GitHub shows this file instead of the project README because it lives in
`.github/`. Upstream has no file at this path, so the two never conflict.

## Layout

| Branch | Holds |
| --- | --- |
| `master` | An exact copy of upstream `axboe/fio` `master`. It never holds an AMD commit. |
| `master-amd` | Upstream `master` plus the fork's CI. The default branch. It holds no change to fio itself. |
| `for-upstream/<name>` | A change to fio itself, based on `master` and proposed to upstream from there. |
| `amd-sync/upstream-master` | The head of the pull request that brings new upstream commits into `master-amd`. |
| `gh-pages` | The nightly results site. Written by workflows only. |

AMD's work is kept in two places:

- **Changes meant for upstream** are on `for-upstream/` branches: support
  for AMD GPUs in fio itself, and the tests and example job files that go
  with it. Each branch is based on `master`, so it holds nothing but
  upstream and that one change.
- **Files that stay in the fork** are on `master-amd`, and are all that
  `master-amd` adds to upstream. They are the CI that needs AMD's
  infrastructure: the nightly and the tests that run in a QEMU guest with
  an emulated AMD GPU (`.github/workflows/amd-*.yml`, `ci/amd/`), and this
  file. They sit at paths upstream does not use, so that merging upstream
  does not conflict with them. The one exception is the triggers of
  upstream's three workflows, `ci.yml`, `qemu.yml` and `cifuzz.yml`, which
  are narrowed so that a change to the fork's CI does not run them.

The workflows on `master-amd` build and test `master` and the
`for-upstream/` branches; they do not test `master-amd` itself, which has
no change to fio.

## Staying in step with upstream

Upstream changes arrive through `master`, once a night:

1. The `AMD Nightly` workflow fast-forwards `master` to upstream `master`.
2. When `master` then has commits that `master-amd` lacks, the workflow
   moves `amd-sync/upstream-master` to the tip of `master` and makes sure
   one pull request from that branch into `master-amd` is open.
3. A maintainer reviews and merges that pull request, with a merge commit.
   The workflow never merges it.

If upstream conflicts with one of the fork's files, merge `master-amd` into
`amd-sync/upstream-master`, resolve the conflict there and push. `master`
stays untouched.

AMD's changes go the other way, to upstream:

1. A change to fio itself is made on a `for-upstream/<name>` branch based
   on `master`. The nightly builds and tests every such branch.
2. It is proposed to `axboe/fio` from that branch.
3. Once upstream takes it, it comes back through the nightly sync, first to
   `master` and then to `master-amd`, and the branch is no longer needed.

## Contributing

A change to the fork's CI or to these documents is a pull request against
`master-amd`. A change to fio itself goes on a `for-upstream/` branch based
on `master`, not into `master-amd`. Do not commit to `master` or `gh-pages`.

A push to a `for-upstream/` branch does not start the VM tests, which are
on `master-amd` only; the next nightly is the first to test the change. To
test it before that, start the workflow by hand:

```bash
gh workflow run amd-vm-tests.yml -f ref=<branch with the change>
```

## Nightly tests

Each night `AMD Nightly` builds `master` and every `for-upstream/` branch
in a QEMU guest with an emulated AMD GPU and NVMe devices that can reach
its memory, runs the tests that need a GPU, and adds the results to the
site at `https://rocm.github.io/fio/`. A test is skipped, not failed, on a
branch that does not have it yet.

More detail is in [AMD CI on the ROCm fork](../ci/amd/README.md): the
nightly, the sync, the tests, the repository settings and the results site.

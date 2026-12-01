# AMD CI on the ROCm fork

How the CI of `ROCm/fio` works: the branches, what the nightly does, the
tests that run in a guest with an emulated AMD GPU, the repository settings
the workflows need, and the results site. The branch layout is introduced
in [.github/README.md](../../.github/README.md).

None of this is meant for upstream fio. It lives at paths upstream does not
use (`ci/amd/`, `.github/workflows/amd-*.yml`, `.github/amd-*.txt`,
`.github/README.md`) so that merging upstream never conflicts with it. The
one change to upstream's files is described under
[Upstream's workflows](#upstreams-workflows).

## Files

| File | |
| --- | --- |
| `.github/workflows/amd-nightly.yml` | The nightly: sync, branch selection, the VM tests of each branch, the report. |
| `.github/workflows/amd-vm-tests.yml` | Builds and tests one ref in a guest. Called by the nightly and by pull requests, and can be started by hand. |
| `.github/workflows/amd-ci-tests.yml` | Checks a pull request that changes the files in this table. |
| `.github/amd-nightly-branches.txt` | The branches the nightly tests. |
| `ci/amd/vm-tests.sh` | Runs in the guest: builds fio and runs the tests. |
| `ci/amd/results_site.py` | Files a run on the results site and renders it. |
| `ci/amd/tests/` | Tests of `results_site.py`. |

## What the nightly does

`AMD Nightly` runs at 04:41 UTC and can be started by hand, optionally with
a list of branches and without the sync. Its jobs:

1. **Sync with upstream.** Fast-forwards `master` to `axboe/fio` `master`.
   If `master-amd` then lacks commits of `master`, moves
   `amd-sync/upstream-master` to the tip of `master` and opens a pull
   request from it into `master-amd`, unless one is open. It never pushes
   to `master-amd` and never merges. If `master` has a commit upstream
   lacks, the job fails and changes nothing: `master` is a mirror.
2. **Select the branches.** Reads `.github/amd-nightly-branches.txt` from
   the default branch. An entry ending in `/*` stands for every branch
   under that prefix. At most 12 branches are tested in one run.
3. **vm**, once per branch. Calls `amd-vm-tests.yml` with the commit the
   branch was at when it was listed.
4. **Report.** Collects the results of every branch into
   `nightly-summary.json`, adds it to `gh-pages` and renders the site. The
   job fails if a branch did not pass, so the run is red when one did not.

The branches are tested whatever the sync did, also when it failed or was
skipped.

## The VM tests

`amd-vm-tests.yml` boots one guest with
[qemu-tool-action](https://github.com/sbates130272/qemu-tool-action): an
emulated AMD GPU and three NVMe namespaces that can reach its memory. It
copies a checkout of the ref under test into the guest, together with
`ci/amd/` of the branch the workflow itself is on, and runs
`ci/amd/vm-tests.sh` there.

The script builds fio with `--enable-libhipfile` and `--enable-rocm-dmabuf`
where the branch's `configure` has those options, compiles with `-Werror`,
and then runs:

| Test | Needs |
| --- | --- |
| `t/libhipfile.py`, on an ext4 filesystem on the third namespace | The script on the branch; fio built with libhipfile |
| `examples/libhipfile-hipfile.fio` and `examples/libhipfile-posix.fio`, with 1 thread per job instead of 16, and the second with 4M instead of 1G per thread | fio built with libhipfile |
| `t/io_uring_dmabuf.py` with `--dmabuf rocm` and with `--dmabuf udmabuf`, on the first two namespaces | The script on the branch; Linux 7.4 in the guest; for `rocm`, the `--enable-rocm-dmabuf` option |
| `examples/dmabuf-rocm.fio` and `examples/dmabuf.fio` | The job file on the branch; Linux 7.4 in the guest |

A test whose needs are not met is recorded as skipped, with the reason, and
does not fail the branch. That is how one script serves `master` and every
`for-upstream/` branch. A branch passes when fio was built and no test
failed.

hipFile's fallback is disabled for these tests
(`HIPFILE_ALLOW_COMPAT_MODE=false`): IO that cannot go directly between the
storage and the GPU fails instead of passing some other way. That path
needs the KFD AIS ioctl of the GPU driver, which the out of tree amdgpu of
the guest image has.

The guest image decides what can run. The image qemu-tool 3.0.0 names has
Linux 7.2, so the dmabuf tests are skipped until the workflow uses an image
with a kernel that can register a dmabuf with io_uring and an amdgpu for
it. Change `qemu-tool-version`, or name the image with a `backing-ref` line
under `fleet`, in `amd-vm-tests.yml`.

The examples are not run with their 16 threads per job. With an emulated
GPU that many threads sharing it hang in the HIP runtime now and then,
waiting for a mutex in `hipMemcpy`, `hipMalloc` and `hipFree`: 3 of 5 runs
of the hipFile example did, 2 of 20 with 2 threads per job and none of 20
with 1. A test that takes more than 15 minutes is killed and recorded as
failed, so a hang costs one test and not the whole job.

To add a test, add it to `main` in `vm-tests.sh` with `run`, or with `skip`
and a reason when the branch or the guest cannot run it.

## Repository settings

| Setting | Value | Why |
| --- | --- | --- |
| Default branch | `master-amd` | Scheduled workflows and the branch list are read from the default branch, and it is the page visitors see. |
| Branch protection on `master-amd` | Pull request required, linear history not required | The sync is merged with a merge commit. |
| Branch protection on `master` | No force pushes | It is a mirror; the sync only fast-forwards it. |
| Actions | Enabled, and the `AMD Nightly` schedule enabled | Scheduled workflows are off by default in a fork, and GitHub switches them off again after 60 days without activity in the repository. |
| Variable `AMD_NIGHTLY_ENABLED` | `true` | Every job checks it, so a copy of the workflow in another fork does nothing on its schedule. A run started by hand does not need it. |
| Secret `AMD_SYNC_TOKEN` | See below | The sync job's pushes and its pull request. |
| Pages | Deploy from a branch, `gh-pages`, `/` | Serves the results site. The nightly creates the branch on its first run; Pages itself has to be switched on once by an administrator. |

`AMD_SYNC_TOKEN` is a fine-grained personal access token whose resource
owner is the organisation, limited to this repository, with:

- **Contents: read and write**, to push `master` and
  `amd-sync/upstream-master`.
- **Workflows: read and write**, because upstream's commits change files
  under `.github/workflows`, and GitHub refuses such a push without it.
  This is why the workflow's own token cannot do the sync.
- **Pull requests: read and write**, to open the sync pull request.

Without the secret the sync job is skipped with a warning and everything
else still runs. The token expires; the sync then fails with "could not
fetch" or "could not fast-forward" until the secret is replaced.

The sync job is the only user of the secret. Everything else runs with the
workflow's own token: read-only, except in the report job, which has
`contents: write` to push to `gh-pages`.

## Upstream's workflows

Upstream's own workflows (`CI`, `QEMU`, `CIFuzz`) run in the fork as they
do upstream, including each time the mirror moves. They need nothing from
AMD and can be left on.

`CI` and `QEMU` start on a push and on a pull request. A pull request from
a branch of this repository is both, so each push to it ran them twice. On
`master-amd` their `push` trigger is limited to `master-amd` itself:

```yaml
on:
  push:
    branches:
      - master-amd
  pull_request:
```

A pull request into `master-amd` then runs them once, on the merge of the
pull request with `master-amd`, and merging it runs them once more on
`master-amd`. `master` and the `for-upstream/` branches have upstream's
files as they are, so a push to one of them still runs both workflows.
This is the only change the fork makes to a file of upstream's. If
upstream changes the `on:` block of those workflows, the sync pull request
conflicts there and the limit has to be put back by hand.

To switch one of these workflows off in the fork without changing its
file:

```bash
gh workflow disable qemu.yml
```

## Pull requests into `master-amd`

A pull request that changes the fork's CI runs `AMD CI Tests`: actionlint
over the AMD workflows, shellcheck over `ci/amd/*.sh`, the tests in
`ci/amd/tests/`, and the VM tests of `master` with the workflow and scripts
of the pull request.

The sync pull request changes none of those paths, so only upstream's
workflows run on it.

## Running one branch by hand

```bash
gh workflow run amd-vm-tests.yml -f ref=for-upstream/<name>
gh workflow run amd-nightly.yml -f branches='master for-upstream/<name>' -f skip-sync=true
```

The first tests one ref and publishes nothing. The second is a nightly
over the branches named, and its results go on the site.

## The results site

`https://rocm.github.io/fio/` is `index.html` on `gh-pages`, rendered by
`results_site.py` from the runs under `data/nightly/`, one JSON file per
run. It shows the latest run test by test for each branch, and whether each
branch passed in the last 30 runs. The newest 60 runs are kept.

The report job commits on top of `gh-pages` and never forces a push. To
render the site from a checkout of `gh-pages`:

```bash
python3 ci/amd/results_site.py render --site <checkout of gh-pages>
```

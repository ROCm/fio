#!/usr/bin/env python3
"""
The results site of the AMD Nightly workflow, a checkout of the gh-pages
branch.

    results_site.py add --site DIR --summary nightly-summary.json
    results_site.py render --site DIR

"add" files one run of the nightly under data/nightly/ and drops the runs
that are older than the newest KEEP_RUNS. "render" writes index.html from
the runs that are there and prints its name. Both only touch those paths.
See ci/amd/README.md.
"""

import argparse
import html
import json
import pathlib
import sys

KEEP_RUNS = 60
HISTORY_RUNS = 30

STYLE = """
body { font: 15px/1.45 system-ui, sans-serif; margin: 2rem auto; max-width: 70rem;
       padding: 0 1rem; color: #1b1f23; }
h1 { font-size: 1.5rem; } h2 { font-size: 1.15rem; margin-top: 2rem; }
table { border-collapse: collapse; margin: .5rem 0 1rem; }
th, td { border: 1px solid #d0d7de; padding: .3rem .6rem; text-align: left;
         vertical-align: top; }
th { background: #f6f8fa; }
.passed { background: #dafbe1; } .failed { background: #ffd8d3; }
.skipped { background: #fff8c5; } .none { color: #6e7781; }
td.cell { text-align: center; padding: .3rem .45rem; }
code { font-size: .92em; } .note { color: #57606a; }
"""


def load_runs(site):
    """The runs on the site, newest first."""
    runs = []
    for path in sorted((site / "data" / "nightly").glob("*.json"), reverse=True):
        try:
            run = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if isinstance(run, dict) and isinstance(run.get("branches"), list):
            runs.append(run)
    return runs


def add(site, summary_path):
    """File a run under its stamp and drop the runs that are too old."""
    summary = json.loads(pathlib.Path(summary_path).read_text())
    stamp = summary["stamp"]
    if not stamp.replace("T", "").replace("Z", "").isdigit():
        sys.exit(f"not a stamp this site files runs under: {stamp!r}")
    nightly = site / "data" / "nightly"
    nightly.mkdir(parents=True, exist_ok=True)
    (nightly / f"{stamp}.json").write_text(json.dumps(summary, indent=1) + "\n")
    for old in sorted(nightly.glob("*.json"), reverse=True)[KEEP_RUNS:]:
        old.unlink()


def branch_status(branch):
    """passed, failed or none, the last for a branch that ran no test."""
    if branch.get("passed"):
        return "passed"
    return "failed" if branch.get("reason") else "none"


def esc(text):
    return html.escape(str(text if text is not None else ""))


def link(url, text):
    if not url:
        return esc(text)
    return f'<a href="{esc(url)}">{esc(text)}</a>'


def when(stamp):
    """20261201T032300Z as 2026-12-01 03:23 UTC."""
    if len(stamp) < 13:
        return stamp
    return f"{stamp[0:4]}-{stamp[4:6]}-{stamp[6:8]} {stamp[9:11]}:{stamp[11:13]} UTC"


def render_latest(run):
    repository = run.get("repository") or ""
    out = [f"<h2>Latest run: {esc(when(run['stamp']))}</h2>"]
    upstream = run.get("upstream_master_sha")
    if upstream:
        out.append(f'<p class="note">Upstream master was at <code>{esc(upstream[:8])}</code>; '
                   f"sync with upstream: {esc(run.get('sync') or 'not run')}.</p>")
    for branch in run["branches"]:
        results = branch.get("results") or {}
        commit = (branch.get("sha") or "")[:8]
        commit_url = (f"https://github.com/{repository}/commit/{branch['sha']}"
                      if repository and branch.get("sha") else None)
        status = branch_status(branch)
        word = {"passed": "passed", "failed": "failed", "none": "no result"}[status]
        out.append(f"<h3><code>{esc(branch['branch'])}</code> at "
                   f"<code>{link(commit_url, commit)}</code>: "
                   f'<span class="{status}">{word}</span></h3>')
        details = []
        if results.get("kernel"):
            details.append(f"guest kernel {esc(results['kernel'])}")
        if results.get("run_url"):
            details.append(link(results["run_url"], "workflow run"))
        if branch.get("reason"):
            details.append(esc(branch["reason"]))
        if details:
            out.append(f'<p class="note">{"; ".join(details)}</p>')
        tests = results.get("tests") or []
        if tests:
            out.append("<table><tr><th>Test</th><th>Result</th><th>Seconds</th>"
                       "<th>Note</th></tr>")
            for test in tests:
                out.append(f"<tr><td>{esc(test.get('name'))}</td>"
                           f'<td class="{esc(test.get("status"))}">{esc(test.get("status"))}</td>'
                           f"<td>{esc(test.get('seconds'))}</td>"
                           f"<td>{esc(test.get('reason'))}</td></tr>")
            out.append("</table>")
    return out


def render_history(runs):
    runs = runs[:HISTORY_RUNS]
    names = []
    for run in runs:
        for branch in run["branches"]:
            if branch["branch"] not in names:
                names.append(branch["branch"])
    out = [f"<h2>Last {len(runs)} runs</h2>",
           "<table><tr><th>Run</th>"
           + "".join(f"<th><code>{esc(name)}</code></th>" for name in names) + "</tr>"]
    for run in runs:
        by_name = {branch["branch"]: branch for branch in run["branches"]}
        cells = []
        for name in names:
            branch = by_name.get(name)
            if branch is None:
                cells.append('<td class="cell none">-</td>')
                continue
            status = branch_status(branch)
            url = (branch.get("results") or {}).get("run_url")
            cells.append(f'<td class="cell {status}" title="{esc(branch.get("reason"))}">'
                         f"{link(url, status)}</td>")
        out.append(f"<tr><td>{esc(when(run['stamp']))}</td>{''.join(cells)}</tr>")
    out.append("</table>")
    return out


def render(site):
    runs = load_runs(site)
    repository = next((run.get("repository") for run in runs if run.get("repository")), "")
    body = ["<h1>fio on AMD GPUs: nightly results</h1>",
            '<p class="note">Each night the branches of '
            f"{link('https://github.com/' + repository if repository else None, repository or 'the fork')} "
            "that are being prepared for upstream fio are built in a QEMU guest with an "
            "emulated AMD GPU, and the tests that need one are run. A test is skipped "
            "when the branch does not have it or the guest cannot run it.</p>"]
    if runs:
        body += render_latest(runs[0]) + render_history(runs)
    else:
        body.append("<p>No run has been published yet.</p>")
    page = ("<!doctype html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">"
            "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
            "<title>fio on AMD GPUs: nightly results</title>"
            f"<style>{STYLE}</style></head>\n<body>\n" + "\n".join(body) + "\n</body></html>\n")
    (site / "index.html").write_text(page)
    return "index.html"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    adder = commands.add_parser("add", help="file one run of the nightly")
    adder.add_argument("--site", required=True, type=pathlib.Path)
    adder.add_argument("--summary", required=True)
    renderer = commands.add_parser("render", help="write index.html and print its name")
    renderer.add_argument("--site", required=True, type=pathlib.Path)
    args = parser.parse_args(argv)

    if args.command == "add":
        add(args.site, args.summary)
    else:
        print(render(args.site))


if __name__ == "__main__":
    main()

# Submission verification

Owner: Liam Mora. Verified December 12, 2026.

## Fresh-copy evidence

Verified revision: `2397341e89b9c6778c65610bbef92610a017449b`.
A separate `git clone --no-local --single-branch --branch main` from the local
repository copied committed Git content into a new directory. This tests a fresh
checkout and environment, not remote authentication or a new network download.
The user separately confirmed that pull request 31 passed GitHub checks and merged.

The clone began with no virtual environment, FORCE archive, trained model bundle
or original evaluation directory. `uv sync --locked` created a new environment:
Python 3.12.14, uv 0.12.10. The repository selects the Python 3.12 series; the
original working environment used 3.12.10.

| Check | Result |
| --- | --- |
| Locked installation | Passed |
| Package setup and environment-local notebook kernel | Passed |
| Ruff on src, tests and scripts | Passed |
| Source distribution and wheel build | Passed |
| Full test invocation in the fresh copy | 251 passed, 8 skipped, 2 warnings in 100.63 seconds |
| Final report notebook execution and aggregate checksums | Passed within the suite |
| Inherited Wine service smoke path | Passed; not FORCE model evaluation |
| Local links in root/notebook README, model card and aggregate README | No missing targets |

Field-data execution tests skip when the archive is absent. This fresh-copy run
does not replace the earlier recorded full-data development notebook checks.
The final notebook executes from committed aggregates alone. No FORCE training,
reserved-well scoring, model selection or tuning was performed in this verification.

Existing warnings concern Starlette's deprecated httpx integration, Windows
notebook event-loop support, and the uv/backend build-version range. They did
not prevent installation, build or verification.

## Preservation and remaining handoff

The original v2 bundle and completed evaluation remain local historical evidence.
The checksum-protected report and metrics are committed under reports/final_v2;
.gitattributes preserves their exact bytes across platforms.

This verification is tied to the revision above. The final follow-up changes only
documentation: correcting the Python version description and recording the checks.
Merge that documentation after its checks pass, synchronize main, confirm a clean
working tree and submit the repository link through the professor's required channel.
The supplied guide says December 15 and no oral defense; the user's earlier
Monday-midnight target is the planning deadline.

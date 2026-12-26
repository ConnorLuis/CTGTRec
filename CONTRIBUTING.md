# Contributing to CTGTRec

## Reproduce an issue

Start with the [CPU example](README.md#try-it-on-cpu). It runs the model,
preprocessing and evaluation on generated inputs, so you can share a failing
case without distributing a dataset. [中文上手指南](docs/QUICKSTART.zh-CN.md)

If the problem only occurs on your data, include the command, commit or tag,
operating system, Python and package versions, and expected and actual behavior.
For preprocessing issues, a few synthetic rows with the same timestamp ties,
identifier layout or split counts are often enough. Include the relevant shapes
and counts from `ct_adj_manifest.json` where useful.

Remove personal identifiers, local paths, credentials and private data from logs.
Do not attach checkpoints, feature arrays or restricted datasets.

## Work on a change

| Area | Entry point | What to check |
| --- | --- | --- |
| Time ordering | [Splitter](preprocessing/build_temporal_split_inter.py) | Ties preserve input order. The last two events remain held out. |
| Graph construction | [Graph builder](preprocessing/build_continuous_time_adj.py) | Only training edges count. Repeated pairs add their weights. |
| Ranking | [CTGTRec](src/models/ctgtrec.py) | The trend uses training timestamps and affects inference only. |
| Evaluation | [Runner](src/utils/quick_start.py) | Selection uses validation data. Report every seed and one final test per seed. |

For a bug fix, add a small test that reproduces the original failure. A useful
first contribution is a minimal example of a file format or ordering edge case
that a current test misses.

## Check the patch

Run commands from the repository root in an isolated Python environment.

```bash
python -m pip install -r requirements-ci.txt
python -m pytest
```

For changes to the model, data loaders, or evaluation, also install CPU PyTorch
and run the integration checks.

```bash
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m pytest tests/test_cpu_demo.py
```

See [testing](docs/TESTING.md) for the CI matrix and the separate procedure
for full research runs.

## Open a pull request

Describe the failure or use case and list commands you ran. If you changed an
experimental setting, explain its effect on comparability with the
[reference configurations](src/configs/final/ctgtrec/README.md). Keep synthetic
checks separate from benchmark claims. Include attribution for adapted code
in [third-party notices](THIRD_PARTY_NOTICES.md) where applicable.

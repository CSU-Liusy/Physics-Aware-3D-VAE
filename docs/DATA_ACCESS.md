# Data download and placement

## Frozen evaluation grids

The revised quantitative benchmark uses 5,000 binary occupancy grids generated
by the archived `procedural-lens-v1` workflow. The author-designated synthetic
data share is listed below. Use downloaded arrays for the benchmark only after
they match the frozen manifest.

> **Download link:** [https://pan.baidu.com/s/1yfQY1he1xiwN17aZ6kE0jw?pwd=gq2p](https://pan.baidu.com/s/1yfQY1he1xiwN17aZ6kE0jw?pwd=gq2p)  
> **Extraction Code:** `gq2p`

## Revised workflow

Place the matching input files in the following layout, relative to the repository root:

```text
revision/protocol/
  manifest.json
  grids/
    syn-p000000-v0.npy
    ...
```

The complete file list, split assignments and file hashes are in the supplied `manifest.json`. The runtime expects 5,000 uint8 32x32x32 arrays: 1,000 parents with five variants, split into 3,500/750/750 cases and 700/150/150 parents. Retain the checked-in manifest (SHA256 `48ec0924b76a1cca26715bb77566646dacb5fe9a3252471f8e4690aae8e01030`).

From the repository root:

```text
python main.py --prepare --out runs/esi_revision_v2
python main.py --all --out runs/esi_revision_v2
```

Preparation validates the files against the frozen protocol. A missing or mismatched input is an error; changing filenames or replacing the manifest does not reproduce the revised experiments. Mesh inputs for the separate original workflow use `main.py legacy` as documented in `legacy/README.md`.

`revision/protocol/grids/` is ignored by Git. Full `python run_tests.py` requires these inputs. Help, `--dry-run`, `--smoke` and `python run_tests.py --scope layout` do not require them. A small smoke run is not a replacement for the published benchmark.

## Exact reconstruction when matching downloads are unavailable

From the outer repository root:

```text
python revision/restore_benchmark.py
python main.py --prepare --out runs/esi_revision_v2
```

The optional first command reconstructs the 5,000 frozen procedural inputs from
their recorded parameters. It checks the manifest and archived generator SHA256,
then checks both occupancy bytes and serialized NPY bytes before installing each
missing file. Existing differing files cause failure and are never replaced. The
manifest, split and scientific results remain unchanged. The archived seeds and
parameters describe replay of the frozen grids. The historical VoxelOreGen seed
values and a source mesh filename-to-grid ID mapping are unavailable in the
archived records. See [Synthetic data provenance](../README.md#synthetic-data-provenance)
for the author-reported generation and curation procedure.

`--check-only` writes no input files and returns exit code 2 for missing but exactly
replayable inputs; `--case-id syn-p000000-v0` selects one manifest case for a small
software check. Omit case selection for the full benchmark. Completed matching
files can be reused after an interruption. The recorded formal environment is
Python 3.10.20 with NumPy 1.26.4; any byte mismatch stops with an error instead of
weakening identity checks. This is data preparation, not a new model experiment.

## Historical VoxelOreGen mesh collection

The historical collection contains 20,000 candidate meshes, including
5,000 manually selected meshes and 15,000 remaining candidates. The
project's historical archive `mining_ply_data.zip` is listed as containing the
15,000 remaining candidate meshes.

- [Baidu Netdisk](https://pan.baidu.com/s/1R6bvNRcXQahQMayiiiWYHw?pwd=nn8i)
- Extraction code `nn8i`

The two download entries give access to the author-designated share and to the
historical archive listed by the project. The remote archive contents were
not independently inspected. See `DATA_ACCESS.json` for the machine-readable
distribution record and the [matched latent-refinement
addendum](../revision/evidence/source_data/matched_latent/README.md) for
the second-round scalar data and scripts.

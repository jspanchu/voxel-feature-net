# Segmentation of flow features on volumes resampled from unstructured grids

## Install

```sh
uv sync
source .venv/bin/activate
```

## Download training data

The training data is organized into prebuilt Zarr stores and uploaded on the Hugging Face Hub dataset repo
[jspanchu/ahmedml-voxel-features](https://huggingface.co/datasets/jspanchu/ahmedml-voxel-features),
so you can skip building them unless you are trying out different n_per_H, or change something in
configs/contract_v1.yaml, or configs/label_rules_v1.yaml.

### AhmedML

The dataset repository comes with the 499 `ahmedml_run<N>.zarr` stores (~364 GB), built with label rules
v1 and contract v1.0, and one metadata CSV per split (the rows of `configs/splits/ahmedml_v1.csv` plus a
`store` column). Each `ahmedml_run<N>.zarr` corresponds to an OpenFOAM simulation run from the
[jspanchu/ahmedml](https://huggingface.co/datasets/jspanchu/ahmedml), which is derived from the
[neashton/ahmedml](https://huggingface.co/datasets/neashton/ahmedml) dataset. May fork has fixed an
inconsistency in wedge ordering that I reported at https://huggingface.co/datasets/neashton/ahmedml/discussions/6
and I also rewrote the VTU files in appeneded-binary format for faster read-back.

```sh
# just grab everything (100s of GB)
hf download jspanchu/ahmedml-voxel-features --repo-type dataset --local-dir data/ahmedML/out_v1

# only pull one run (about 1GB)
hf download jspanchu/ahmedml-voxel-features --repo-type dataset --local-dir data/ahmedML/out_v1 \
    --include "ahmedml_run280.zarr/*"

# one split: train, validation, test_interp or test_extrap
split=validation
hf download jspanchu/ahmedml-voxel-features metadata/$split.csv --repo-type dataset --local-dir data/ahmedML/out_v1
hf download jspanchu/ahmedml-voxel-features --repo-type dataset --local-dir data/ahmedML/out_v1 \
    $(tail -n +2 data/ahmedML/out_v1/metadata/$split.csv | awk -F, '{printf "--include %s/* ", $NF}')
```

## Build training data

```sh
# one case, from run files already on disk in <data>/run_<N>/
voxel-feature-net-build-case --dataset ahmedml --run 1 --data <data> --out out_v1 --save-vti

# many runs: each run is downloaded from the dataset's Hugging Face repo (hf_repo in its YAML) into a
# temporary work folder, built, and its downloaded files deleted, so only the Zarr stores are kept
voxel-feature-net-batch --dataset ahmedml --runs 1-499 \
    --out /data2/voxel-feature-net-data/ahmedML/out_v1 --workers 6
voxel-feature-net-batch --dataset windsorml --runs 0-349 --out /data2/voxel-feature-net-data/windsorML/out_v1   # ~80 GB per build
```

## Train

Build the sampling index (used to provide centers of voxel patches during training) of the train split
once (cached, restartable), then train the 3D UNet with `pilot.py`, on one GPU or multiple with `torchrun`:

```sh
python src/voxel_feature_net/scripts/ahmedml/build_index.py \
    --out data/ahmedML/out_v1 --csv configs/splits/ahmedml_v1.csv --cache data/ahmedML/index

torchrun --nproc_per_node=2 src/voxel_feature_net/scripts/ahmedml/pilot.py \
    --stores data/ahmedML/out_v1 --cache data/ahmedML/index --out runs/pilot
```

By default it trains on the 100-run pilot subset of the train split (`--subset 368` uses full train split) and
validates on 10 validation runs (`--val-count`). `best.pt` (best validation IoU), `last.pt`
and `curves.png` are output into the `<out>` directory. The `--overfit RUN` trains and validates on one
run as a sanity check; `--resume <pt> --start-epoch N` continues an earlier run. See `pilot.py --help` for the rest.

## Inference on an unseen case

Inference takes as input a raw AhmedML-family volume and produces volume renderings of the vortex and
shear-layer classes. There are three methods: net, baseline, and labels.

Each method reads the .vtu and writes `<out>_<view>.png`, and `net` also writes `<out>_<view>_uncertainty.png`,
the entropy of its three class probabilities over `ln 3` (0 certain, 0.63 an even split between two classes, 1
all three equally likely). These are close-ups of the body and its near wake; `<out>_<view>_domain.png` (and
`<out>_<view>_domain_uncertainty.png`) frame the whole grid:

```sh
# get a case (here test_interp run 280)
hf download jspanchu/ahmedml run_280/volume_280.vtu run_280/ahmed_280.stl --repo-type dataset --local-dir data

common="data/run_280/volume_280.vtu --body data/run_280/ahmed_280.stl --dataset configs/datasets/ahmedml.yaml
        --contract configs/contract_v1.yaml --rules configs/label_rules_v1.yaml --views side top rear"
voxel-feature-net-infer $common --method net --checkpoint runs/pilot/best.pt --out out/run280_net
voxel-feature-net-infer $common --method baseline --out out/run280_baseline  # the rules on the grid's gradients
voxel-feature-net-infer $common --method labels --out out/run280_labels      # the rules on the native mesh's gradients
```

The net (`UNet3D(n_in=3, n_out=3)`) takes features in [-1, 1], with -1 meaning "no feature", and does no
thresholding of its own. From a .vtu, `infer` squashes lambda2\*, Q\* and |omega|\* around the thresholds
`--tau-lambda2` and `--tau-omega` (default: those of `label_rules_v1.yaml`, which the pilot trains with, see
`LabelRules.squash`). To feed the net your own features, compute and squash them into [-1, 1] on a
voxel grid, save them as point arrays of a .vti, and name them in channel order:

```sh
voxel-feature-net-infer inputs.vti --arrays a b c --checkpoint runs/pilot/best.pt --out out/mine [--body body.stl]
```

## Results

The `results.py` makes the result figures and tables of a trained net on the AhmedML test splits, from the outputs
of three earlier steps:

```sh
# 1. scores of the net and the baseline against the native-mesh labels, one JSON per run and split
for split in test_interp test_extrap; do
    voxel-feature-net-evaluate --checkpoint runs/pilot/best.pt --baseline --split $split \
        --stores data/ahmedML/out_v1 --out runs/pilot/eval_$split
done

# 2. renders and timing logs of net, baseline and labels with infer, on every scored test run; runs in
#    SHOW (default 492 463 186 318) render all views into out/
src/voxel_feature_net/scripts/ahmedml/time_methods.sh runs/pilot/best.pt data/ahmedML/timing out/timing

# 3. the figures (into figures/) and the timing table
python src/voxel_feature_net/scripts/ahmedml/results.py iou --eval runs/pilot --fig figures
python src/voxel_feature_net/scripts/ahmedml/results.py views --runs 492 463 186 318 --renders out --fig figures
python src/voxel_feature_net/scripts/ahmedml/results.py timing --logs out/timing
```

- `iou` writes `iou_<split>.png`: each run's IoU of net and baseline against slant angle, with the IoU pooled
  over the split.
- `views` writes `views_run<N>.png` and `views_run<N>_domain.png`: baseline, net, truth and net uncertainty,
  one row per view.
- `timing` prints the mean and standard deviation of each method's per-stage time and peak memory.

If you train with `--levels` other than 5, pass the same value to `voxel-feature-net-evaluate`.

## Tests

```sh
uv run pytest
```

## Layout

```sh
configs/contract_v1.yaml        input contract v1.0: n_per_H and the SDF (signed-distance-field) band (units of H)
configs/label_rules_v1.yaml     rules v1 that contains the thresholds applied to Q*, lambda2* and |omega|* in (units of H) to generate labels
configs/datasets/*.yaml         per-dataset case parameters: files, field names and source (point or cell), U_inf, frame, ground
src/voxel_feature_net/               # Listed in typical workflow order
    config.py                   loads the contract, label_rules and dataset YAML
    geometry.py                 Read body STL, compute voxel grid on the mesh axes, and SDF from body. 
    preprocess.py               Go from unstructured mesh to model input features (shared by training and inference)
    vortex_identification_criteria.py  Q*, lambda2*, |omega|* on the native mesh (label teacher)
    label.py                    applies label rules v1 as thresholds to the vortex identification criteria on the voxel grid
    io.py                       Zarr v3 case store, vti writer, provenance (git commit, input SHA-256)
    build_case.py               generate one training case, end to end (CLI: voxel-feature-net-build-case)
    batch.py                    executes build_case.py for a large batch of runs, downloading vtu files in parallel.
    loader.py                   96^3 training patches from the case stores of one split (PyTorch dataset)
    baseline.py                 the rules on the grid's own gradients: the baseline, and the net's input features
    infer.py                    unseen case, end to end: raw mesh -> features -> probabilities -> renders (CLI: voxel-feature-net-infer)
    render.py                   GPU volume rendering of the probabilities, one colour per feature
    scripts/ahmedml/
        fix_wedges.py           rewrites the AhmedML VTUs with VTK's wedge point order (source of jspanchu/ahmedml)
        figures.py              progress figures from the ahmedml_run<N>.zarr stores
        make_splits.py          assigns every run to a split (configs/splits/ahmedml_v1.csv)
        build_index.py          builds and caches the sampling index of every run of a split, in parallel (restartable)
        pilot.py                trains the 3D UNet on the pilot subset, single GPU or torchrun (--overfit RUN for one run)
        orient_eval.py          scores checkpoints on re-oriented validation cases (axis permutations and flips)
        time_methods.sh         times net, baseline and native-mesh labels with infer on every scored test run
        results.py              test-split IoU figures, render grids per run, and the timing table
tests/                          verification suite (pytest)
```

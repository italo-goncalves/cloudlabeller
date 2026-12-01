# Training losses for imbalanced Classes

*Experiment of 2026-11-29, on the Lomito project. Script:
[`tools/experiments/compare_losses.py`](../../tools/experiments/compare_losses.py),
figures: [`plot_losses.py`](../../tools/experiments/plot_losses.py); the losses are
[`ml/losses.py`](../../cloudlabeller/ml/losses.py), tested in
[`tests/test_losses.py`](../../tests/test_losses.py).*

## Question

Lomito's ten Classes are far from even: LAM has 5.1 million labelled
pixels, TUF 38 thousand and LEO 51 thousand (the painted photos at 1/8).
Does a loss that weighs the rare Classes up label photos better than plain
cross-entropy?

## Method

- **The losses** (all skip unlabelled pixels, in the loss and in its
  normalisation, and take the label sources' per-Tile and per-pixel weights):
  - `cross_entropy`, with or without inverse-frequency Class weights
    (`balance_classes`: `n / (K' n_c)` over the Classes present in the training
    Tiles, averaging 1 per labelled pixel, capped at 10);
  - `focal`, γ = 2;
  - `dice`, soft Dice averaged over the Classes present in the batch;
  - `cross_entropy_dice`, the sum, with or without Class weights on its
    cross-entropy term.
- **Data.** The 29 painted photos at 1/8 of their size, cut into Tiles of
  256 × 256 (2048 px, shrink 8; overlap 0.35). Three splits, each holding out
  a quarter of the photos whole; every loss trains on the same split (a paired
  comparison).
- **Model and training.** 16 channels, 4 blocks, dropout 0.1, 5 × 5 filters;
  batch 2, the app's mirror/slide/gamma augmentation (5 rolls), at most
  30,000 steps (12 epochs), stopping after 10 epochs without a better
  validation loss and keeping the best epoch.
- **Scoring.** The held-out photos predicted whole, through the app's Tile
  blending (`ml.inference.predict`), scored on their labelled pixels:
  accuracy, mean IoU and mean recall over the Classes, IoU per Class.
  Validation losses aren't compared: each loss measures something else.

## Results

| Loss | mean accuracy | mean IoU | mean recall |
|---|---|---|---|
| cross-entropy | 0.712 | 0.383 | 0.480 |
| cross-entropy, balanced | 0.681 | **0.461** | **0.672** |
| focal | 0.703 | 0.394 | 0.495 |
| Dice | 0.343 | 0.065 | 0.150 |
| cross-entropy + Dice | **0.722** | 0.458 | 0.579 |
| cross-entropy + Dice, balanced | 0.638 | 0.399 | 0.607 |

IoU of the rare Classes, pooled over the splits:

| Loss | ETRC | TUF | ETRP | LEO |
|---|---|---|---|---|
| cross-entropy | 0.02 | 0.08 | 0.00 | 0.29 |
| cross-entropy, balanced | **0.14** | **0.38** | **0.13** | 0.58 |
| cross-entropy + Dice | 0.02 | 0.35 | 0.00 | **0.61** |

- **Balancing finds the rare Classes.** Balanced cross-entropy is the only
  loss that predicts ETRC and ETRP at all, and it has the best recall over
  the Classes, for about 3 points of accuracy.
- **Cross-entropy + Dice** ties it on mean IoU, with the best accuracy, but
  still misses ETRC and ETRP.
- **Dice alone doesn't train** here: its best epoch was usually the first.
  With batches of 2 and 10 Classes, most batches hold a few Classes, and
  their soft Dice gives a weak, noisy gradient from scratch. (The loss is
  right: it matches a NumPy reference in the tests.)
- **Focal** is barely better than plain cross-entropy.

## Caveats

- **Run-to-run noise is as large as most differences.** Training on the GPU
  isn't deterministic: re-running a split with the same seed moved its mean
  IoU by up to 0.15. Balanced cross-entropy's lead in recall held on every
  split; its lead in mean IoU over cross-entropy + Dice did not. The
  follow-up experiments measure the noise with a second seed
  ([augmentation.md](augmentation.md)).
- One project, three splits, 29 photos (7 held out in each split).

## Recommendation

Balanced cross-entropy, for the rare Classes it recovers. The augmentation
experiments train with it. Pure Dice stays available but isn't worth
choosing.

## Reproducing

From WSL, with the app's Environment (the only Python with the GPU) and the
repository first on the path:

    PYTHONPATH=<repo> python tools/experiments/compare_losses.py PROJECT OUT \
        --class-names ETRD,GST,HET,LAM,LMT,ETRC,VEG,TUF,ETRP,LEO
    PYTHONPATH=<repo> python tools/experiments/plot_losses.py OUT --class-names ...

`--only-split N --save-predictions` re-trains one split and writes the
held-out photos' labels, which `plot_losses.py` draws beside the painted ones.

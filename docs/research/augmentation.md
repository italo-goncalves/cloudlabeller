# Augmentation and test-time flips

*Experiments of 2026-11-30 and 2026-12-01, on the Lomito project. Script:
[`tools/experiments/compare_augmentations.py`](../../tools/experiments/compare_augmentations.py);
the augmentations are [`ml/tile_dataset.py`](../../cloudlabeller/ml/tile_dataset.py)'s
`jitter_colour` and `warp`, the flips `ml.inference.with_flips`.*

## Question

The U-Net learns the training photos fast and then stops generalising: with
the earlier set-up its best epoch was the 3rd to 5th, when training accuracy
reached 0.90 and the held-out photos' 0.75. A new photo of the same face
differs in light, distance and angle. Does showing the network more of that
variety, or averaging out its mistakes, help?

## Method

Same data, model and scoring as [loss-functions.md](loss-functions.md),
all with balanced cross-entropy, and:

- **Colour jitter**: brightness ± 0.1, contrast and saturation × 0.74–1.35
  per sample; no hue shift (a rock's hue often tells its Class).
- **Warp**: zoom × 0.74–1.35 and rotation ± 15° about the Tile's centre;
  the mask and weights move with the image, and pixels from outside the
  Tile are unlabelled.
- **Test-time flips**: each Tile predicted as is and mirrored, the two
  averaged. Every model is scored both ways.
- **Noise.** The baseline is trained with a second seed on every split.
  (`enable_op_determinism` makes a run repeat exactly, a test checks it,
  but triples the time per epoch; the second seed was cheaper.)

Two runs:

1. All four combinations, training capped at 12 epochs, patience 5.
2. Baseline against warp, trained until 10 epochs pass without a better
   validation loss (at most 60).

## Results

**1. Capped at 12 epochs.** The baseline's two seeds differed by 0.006,
0.046 and 0.031 mean IoU on the three splits: a single difference below
about 0.04 means little unless it repeats.

| | mean IoU | mean recall |
|---|---|---|
| baseline (2 seeds) | 0.453 | 0.650 |
| colour | 0.425 | 0.653 |
| warp | 0.472 | 0.713 |
| colour + warp | 0.459 | 0.713 |

Colour jitter hurt, most on HET (IoU 0.30 → 0.20): colour is evidence on a
sedimentary face. Warp raised recall on every split, but its best epoch was
the 9th to 12th of 12: the cap stopped it still improving.

**2. Trained to convergence.**

| | split 0 | split 1 | split 2 | mean IoU | mean recall |
|---|---|---|---|---|---|
| baseline | 0.386 | 0.370 | 0.526 | 0.427 | 0.661 |
| baseline + flips | 0.385 | 0.380 | 0.538 | 0.434 | 0.668 |
| warp | 0.486 | 0.500 | 0.542 | 0.509 | 0.759 |
| warp + flips | 0.498 | 0.510 | 0.552 | **0.520** | **0.770** |

(mean IoU per split)

- **Warp is the largest gain found so far**: +0.08 mean IoU and +0.10
  recall on average, +0.10 to +0.13 IoU on two splits, two to three times
  the seed noise. Its best epoch moved from the 3rd–5th to the 12th–28th:
  the baseline's validation loss turns up after epoch 5, warp's keeps
  falling. It helped the mid-sized Classes most: HET 0.19 → 0.42,
  LMT 0.25 → 0.41, ETRC 0.15 → 0.25, ETRP 0.17 → 0.27. TUF fell
  (0.37 → 0.29): its beds are thin, and a zoom-out thins them further.
- **Flips** gave +0.001 to +0.014 mean IoU on 20 of the 21 models scored
  in the two runs, and −0.001 on one: small and steady.

## Caveats

- One project, three splits. Warp's gain is consistent across them, but
  its size on other faces is unknown.
- **Cost.** Warp trains longer before it stops (13–22 minutes against 9
  here). Flips double the prediction's GPU time.

## Recommendation

Warp on by default in Train, flips on by default in Predict (both can be
turned off). Colour jitter stays in the code, off and not offered.

## Reproducing

    PYTHONPATH=<repo> python tools/experiments/compare_augmentations.py PROJECT OUT \
        --no-determinism --class-names ETRD,GST,HET,LAM,LMT,ETRC,VEG,TUF,ETRP,LEO
    PYTHONPATH=<repo> python tools/experiments/compare_augmentations.py PROJECT OUT2 \
        --no-determinism --configs base,warp --repeats 1 --epochs 60 --patience 10 ...
    PYTHONPATH=<repo> python tools/experiments/plot_losses.py OUT2 --results augmentations.json

With `progress_page` on the path the runs write a live progress page.

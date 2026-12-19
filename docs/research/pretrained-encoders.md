# Pretrained encoders

*Experiment of 2026-12-01, on the Lomito project. Script:
[`tools/experiments/compare_encoders.py`](../../tools/experiments/compare_encoders.py);
the networks are [`ml/encoders.py`](../../cloudlabeller/ml/encoders.py)'s
`build_encoder_unet`.*

## Question

The U-Net learns every filter from the few dozen photos a user paints. A
network trained on ImageNet's 1.3 million photos already knows edges,
textures and grain at many scales. Does a U-Net whose encoder is such a
network label held-out photos better?

## Method

Same data and scoring as [augmentation.md](augmentation.md): Tiles of the 29
painted photos at 1/8 (256 px), split by whole photos into 3 train/held-out
splits, held-out photos predicted whole and scored on their labelled pixels,
without and with test-time flips. All runs use balanced cross-entropy, warp
and batch 10.

- **unet**: the user's U-Net (2.96 M parameters), one phase at learning
  rate 1e-4, stopped after 10 epochs without a better validation loss.
- **mobilenetv2** (8.30 M) and **efficientnetb0** (10.12 M): the backbone
  without its head is the encoder; the user's `decoder_block` is the
  decoder, fed the backbone's last layer at strides 2–32 (each squeezed by a
  1 × 1 convolution) and a full-resolution `encoder_block` on the input.
  BatchNorm stays frozen. Phase 1 trains the decoder with the encoder frozen
  (1e-4, at most 20 epochs, patience 5); phase 2 trains everything at 1e-5
  (at most 60 epochs, patience 10). The weights kept are the best epoch of
  either phase.

## Results

| | split 0 | split 1 | split 2 | mean IoU | mean recall | minutes |
|---|---|---|---|---|---|---|
| unet | 0.362 | 0.470 | 0.558 | 0.463 | 0.705 | 14–18 |
| unet + flips | 0.369 | 0.478 | 0.565 | 0.471 | 0.706 | |
| mobilenetv2 | 0.566 | 0.586 | 0.643 | 0.598 | 0.804 | 19–26 |
| mobilenetv2 + flips | 0.583 | 0.592 | 0.655 | 0.610 | 0.813 | |
| efficientnetb0 | 0.570 | 0.629 | 0.661 | 0.620 | 0.829 | 21–36 |
| efficientnetb0 + flips | 0.584 | 0.641 | 0.671 | **0.632** | **0.837** | |

(mean IoU per split)

- **Both pretrained encoders beat the U-Net on every split**, by 0.09 to
  0.21 mean IoU: two to five times the seed noise (about 0.04). Accuracy
  rose from 0.70 to 0.83.
- **EfficientNetB0 led MobileNetV2** on all three splits, but by 0.004 to
  0.043: within the noise.
- Every Class gained except TUF (0.33 either way). The largest gains were
  the mid-sized and rare Classes: LMT 0.32 → 0.67, ETRC 0.17 → 0.45,
  ETRP 0.11 → 0.60 (EfficientNetB0), HET 0.37 → 0.54, LEO 0.47 → 0.62.
- **Flips** added 0.006 to 0.017 on all nine models, as before.
- **The phases.** Fine-tuning lowered the validation loss below the frozen
  phase's best in five of the six runs; the kept epoch came from phase 1
  only for MobileNetV2 on split 2. EfficientNetB0's frozen phase on split 2
  hit its 20-epoch cap still improving, and fine-tuning then ran 33 more.

## Caveats

- One project, three splits, as before.
- **The U-Net at batch 10 did worse than at batch 2** in the augmentation
  experiment (0.471 against 0.520 with warp and flips; split 0 fell from
  0.50 to 0.37). Against that better U-Net the pretrained encoders still
  gain about 0.1 mean IoU.
- **Cost.** Training took 1.5× (MobileNetV2) and 1.75× (EfficientNetB0) as
  long on average, and the networks have 3× the U-Net's parameters (about
  33 MB and 40 MB of weights, against 12 MB). Prediction time wasn't
  measured.
- The ImageNet weights download once (9 MB for MobileNetV2, 17 MB for
  EfficientNetB0). An offline install would need them bundled.
- Tile size / shrink must divide by 32.

## Recommendation

Offer a pretrained encoder in Model settings, EfficientNetB0 by default for
new models, with MobileNetV2 as the lighter choice and the U-Net kept for
existing models. Before that, check that a saved model with the scaling
layer loads in the Environment's Keras without `safe_mode` problems.

## Reproducing

    PYTHONPATH=<repo> python tools/experiments/compare_encoders.py PROJECT OUT \
        --class-names ETRD,GST,HET,LAM,LMT,ETRC,VEG,TUF,ETRP,LEO
    PYTHONPATH=<repo> python tools/experiments/plot_losses.py OUT --results encoders.json \
        --class-names ETRD,GST,HET,LAM,LMT,ETRC,VEG,TUF,ETRP,LEO

With `progress_page` on the path the run writes a live progress page.

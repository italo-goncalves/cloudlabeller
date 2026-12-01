# Roadmap

*This file decides what comes next and in what order. It holds no design:
the design lives in [DESIGN.md](../DESIGN.md) and the decisions in
[adr/](adr/). **Now** is the next release, with what "done" means. **Next**
lists the themes after it, in order, each with the reason it comes where it
does. **Later** is unordered. **Dropped** records what was taken off, and
why, so it isn't proposed again. An item moves by editing this file, and
leaves the file when it is built.*

Last released: **0.4.1** (2026-12-01), training: balanced cross-entropy
and the other losses in `ml/losses.py`, zoom-and-rotate augmentation and
test-time flips, on by default (`docs/research/augmentation.md`). Before it,
**0.4.0** (2026-11-28), Surveys. A Project is divided into
Surveys, each with its own Photos and kept Reconstructions, aligned by a
stored transform and tied together by GCPs
([ADR-0005](adr/0005-reconstructions-are-kept-and-aligned-by-a-stored-transform.md)).
The U-Net learns and predicts on Tiles, with an Uncertainty per pixel, and
every label keeps its source, so predictions only fill gaps and never train
the network
([ADR-0006](adr/0006-labels-keep-their-source-and-predictions-only-fill-gaps.md)).

---

## Now

Not chosen yet: by default, the first theme in **Next**.

---

## Next

1. **0.5.0: comparing Surveys.**
   - DEM GeoTIFF export, built from the mesh's topmost surface (or from the
     dense cloud), with an optional Class map.
     - The cell size defaults to about twice the ground pixel size.
     - Exported in the export frames (Local ENU, or a projected CRS with
       EGM96), as float32 with nodata −9999, written with rasterio.
   - The multi-survey view:
     - a signed distance from the compared Survey's mesh to the reference
       Survey's surface;
     - cut, fill and net volumes from the DEM difference inside a drawn
       region;
     - differences below the level of detection, about
       `1.96·√(rmsA² + rmsB²)`, shown as no change and left out of the
       volumes.
   - Label transfer between aligned Surveys, cloud to cloud by nearest
     point.

   *Why here:* everything here needs Surveys aligned into one Project frame.
2. **The ML track**, which can run alongside 0.5.0 because it
   leaves the data model alone.
   - ~~Losses in a new, unlocked `ml/losses.py`~~ (done in 0.4.1):
     cross-entropy with optional inverse-frequency Class weights, focal,
     soft Dice and cross-entropy + Dice, all ignoring unlabelled pixels. On
     Lomito, balanced cross-entropy recovered the rare Classes best
     (`docs/research/loss-functions.md`). Warp augmentation and test-time
     flips came out of the same work and are on by default
     (`docs/research/augmentation.md`).
   - Diagnostics saved with each model and shown in a Model pane:
     - curves per epoch, training against validation;
     - a confusion matrix plus IoU, precision and recall per Class;
     - the same metrics per Survey.
   - Validation by random Photos (the default) or by holding out whole
     Surveys.

   *Why here:* the Survey diagnostics and the held-out Survey need Surveys.
   The losses don't.
3. **Georeferencing Tier 3: the full treatment.**
   - Bundle adjustment constrained by GCPs (may need pycolmap work).
   - DJI RTK/PPK coordinates, weighted by each photo's accuracy.
   - Orthophoto export.

   *Why here:* it builds on the GCPs and Marks.

## Later

- **Normal maps at the network's size**: splat the dense cloud's normals
  straight into the shrunk Tile (with shrink 8, 64 times fewer pixels)
  instead of at full size and shrinking. Predict already keeps each photo's
  normal map at the network's size (`cache/normals`, about 0.9 MB a photo),
  so only the first Predict after a new dense cloud pays the ~1.5 s a photo
  of making them, and training pays it every time. Training must use the
  same path, so normals models trained before would need retraining.
- **Active learning**: the model proposes which uncertain photos to label
  next, ranked by their Uncertainty.
- **Ground-scale Tiles**: a Tile size in metres from each photo's ground
  pixel size, so Surveys flown at different heights see the same ground.
- **Random-crop training**: Tiles drawn again every epoch through a
  streaming input pipeline, instead of a fixed grid held in memory.
- **Photo-to-photo label transfer by feature matching**, as in
  `unet_tools`' `transfer_labels`.
- **Out-of-core clouds**: COPC streaming once clouds outgrow the viewer's
  point budget. This needs a permissive COPC writer, such as copclib or PDAL.
- **Assisted 2D labelling**: polygon, superpixel or click-to-segment
  (SAM-style).
- **macOS and Linux installers**, when someone asks for them.
- **TensorFlow beyond 2.19.** This touches the locked U-Net, so it is a
  separate decision.

## Dropped

- **The portable zip** (941 MiB): replaced in 0.3.0 by an installer of tens
  of MB that downloads the Environment on first run (ADR-0002).
- **Restyling the Qt app** with GeoScape's tokens: it yields no installer and
  nothing shared with GeoScape (ADR-0002).

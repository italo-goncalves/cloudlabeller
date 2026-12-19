// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Ítalo Gomes Gonçalves

// Model settings worked out as the user types: what the network will see,
// and the Tile size box stepping in powers of two. The Engine still checks
// the settings when they are saved (`ModelSpec.validate`); this mirrors it.

import { isPretrained, type ModelSpec } from "../engine/api";

/** The side the network sees (the Tile shrunk), or why these settings can't build it. */
export function networkSize(spec: ModelSpec): { size: number | null; problem: string | null } {
  const { tile_size: tile, shrink, overlap, blocks } = spec;
  if (![1, 2, 4, 8].includes(shrink))
    return { size: null, problem: "The shrink factor must be one of 1, 2, 4, 8." };
  if (tile < 32 || tile % shrink)
    return {
      size: null,
      problem: `The Tile size (${tile} px) must be at least 32 and a multiple of the shrink factor (${shrink}).`,
    };
  const size = Math.floor(tile / shrink);
  if (!(overlap >= 0 && overlap < 0.5))
    return { size, problem: "The overlap must be at least 0 and less than half a Tile." };
  if (isPretrained(spec)) {
    if (spec.normals)
      return {
        size,
        problem:
          "A pretrained encoder reads RGB only: turn off the normals, or choose the U-Net encoder.",
      };
    if (size % 32)
      return {
        size,
        problem: `The network sees ${size} × ${size} px, which a pretrained encoder can't halve five times evenly: it must be a multiple of 32. Change the Tile size or the shrink factor.`,
      };
    return { size, problem: null };
  }
  const step = 2 ** Math.floor(blocks);
  if (size % step)
    return {
      size,
      problem: `The network sees ${size} × ${size} px, which ${blocks} max-pooling blocks can't halve evenly: it must be a multiple of ${step}. Change the Tile size or the shrink factor.`,
    };
  return { size, problem: null };
}

/**
 * The Tile size after the box changed from `prev` to `next`. A step of one,
 * which is what the box's arrows and the arrow keys make, doubles or halves
 * instead (to the power of two above or below, within `min`..`max`); a typed
 * number is kept as it is.
 */
export function powerOfTwoStep(prev: number, next: number, min: number, max: number): number {
  if (next === prev + 1) return Math.min(max, 2 ** (Math.floor(Math.log2(prev)) + 1));
  if (next === prev - 1) return Math.max(min, 2 ** (Math.ceil(Math.log2(prev)) - 1));
  return next;
}

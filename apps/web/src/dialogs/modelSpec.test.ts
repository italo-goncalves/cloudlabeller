// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Ítalo Gomes Gonçalves

import { describe, expect, it } from "vitest";
import type { ModelSpec } from "../engine/api";
import { networkSize, powerOfTwoStep } from "./modelSpec";

const spec = (p: Partial<ModelSpec>): ModelSpec => ({
  tile_size: 1024,
  shrink: 2,
  overlap: 0.35,
  min_labelled: 0.05,
  channels: 16,
  blocks: 4,
  dropout: 0.3,
  filter_size: 3,
  normals: false,
  ...p,
});

describe("networkSize", () => {
  it("is the Tile shrunk", () => {
    expect(networkSize(spec({}))).toEqual({ size: 512, problem: null });
    expect(networkSize(spec({ shrink: 4 }))).toEqual({ size: 256, problem: null });
  });
  it("says why the blocks can't halve it", () => {
    const r = networkSize(spec({ tile_size: 1000, shrink: 2 }));
    expect(r.size).toBe(500);
    expect(r.problem).toContain("multiple of 16");
  });
  it("refuses a Tile the shrink factor doesn't divide", () => {
    expect(networkSize(spec({ tile_size: 1001 })).problem).toContain("multiple of the shrink");
  });
});

describe("powerOfTwoStep", () => {
  it("doubles and halves on the box's arrows", () => {
    expect(powerOfTwoStep(512, 513, 32, 8192)).toBe(1024);
    expect(powerOfTwoStep(512, 511, 32, 8192)).toBe(256);
  });
  it("goes to the nearest power of two from any other size", () => {
    expect(powerOfTwoStep(712, 713, 32, 8192)).toBe(1024);
    expect(powerOfTwoStep(712, 711, 32, 8192)).toBe(512);
  });
  it("stays within the limits", () => {
    expect(powerOfTwoStep(8192, 8193, 32, 8192)).toBe(8192);
    expect(powerOfTwoStep(32, 31, 32, 8192)).toBe(32);
  });
  it("keeps a typed size", () => {
    expect(powerOfTwoStep(512, 768, 32, 8192)).toBe(768);
  });
});

// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Ítalo Gomes Gonçalves

import { describe, expect, it } from "vitest";
import { needsWide } from "./common";

describe("needsWide", () => {
  it("keeps short questions narrow", () => {
    expect(needsWide(["Delete"])).toBe(false);
    expect(needsWide(["Keep existing", "Overwrite"])).toBe(false);
  });
  it("widens Images → Cloud's three answers, which overflowed a narrow dialog", () => {
    expect(
      needsWide([
        "Only mine, replacing the cloud's labels",
        "All labels, merged",
        "All labels, predictions too",
      ]),
    ).toBe(true);
    expect(needsWide(["Only mine, replacing the cloud's labels", "All labels, merged"])).toBe(true);
  });
});

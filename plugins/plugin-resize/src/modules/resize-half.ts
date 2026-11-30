import { Bitmap } from "@jimp/types";

/**
 * Resize an RGBA bitmap to exactly half its width and height.
 *
 * This is a fused, row-major implementation of the default two-pass
 * (width then height) bilinear resizer in `resize.ts` for the special case
 * where both ratio weights are exactly 2.
 *
 * It produces byte-for-byte identical output to the general resizer while
 * avoiding the intermediate full-resolution width-pass buffer and the
 * column-major memory access pattern that make the general path slow.
 *
 * Only call this when `width` and `height` are even.
 */
export function resizeHalf(bitmap: Bitmap): Bitmap {
  const width = bitmap.width;
  const height = bitmap.height;
  const targetWidth = width >> 1;
  const targetHeight = height >> 1;

  const src = bitmap.data;
  const out = Buffer.allocUnsafe(targetWidth * targetHeight * 4);

  const srcRowSize = width << 2;
  const outRowSize = targetWidth << 2;

  for (let oy = 0; oy < targetHeight; oy++) {
    // The height pass combines width-pass rows 2*oy and 2*oy + 1.
    const row0 = oy * 2 * srcRowSize;
    const row1 = row0 + srcRowSize;
    const outRow = oy * outRowSize;

    for (let ox = 0; ox < targetWidth; ox++) {
      // Four source pixels contributing to this output pixel.
      const p00 = row0 + (ox << 3);
      const p01 = p00 + 4;
      const p10 = row1 + (ox << 3);
      const p11 = p10 + 4;

      const a00 = src[p00 + 3]!;
      const a01 = src[p01 + 3]!;
      const a10 = src[p10 + 3]!;
      const a11 = src[p11 + 3]!;

      const o = outRow + (ox << 2);

      if ((a00 & a01 & a10 & a11) === 255) {
        // Fully opaque block: the float path is exactly
        // round((c00 + c01 + c10 + c11) / 4) for each channel, which is
        // equivalent to (sum + 2) >> 2 for non-negative bytes. This keeps
        // the bytes identical while staying on the integer fast path.
        out[o] = (src[p00]! + src[p01]! + src[p10]! + src[p11]! + 2) >> 2;
        out[o + 1] =
          (src[p00 + 1]! + src[p01 + 1]! + src[p10 + 1]! + src[p11 + 1]! + 2) >>
          2;
        out[o + 2] =
          (src[p00 + 2]! + src[p01 + 2]! + src[p10 + 2]! + src[p11 + 2]! + 2) >>
          2;
        out[o + 3] = 255;
        continue;
      }

      // Width pass on source row 0: ratio weight 2 means each output pixel
      // averages exactly two input pixels. Transparent pixels do not
      // contribute colour, but their alpha still counts.
      let xr = 0;
      let xg = 0;
      let xb = 0;
      const xa = (a00 + a01) * 0.5;
      const xTrust = (a00 ? 1 : 0) + (a01 ? 1 : 0);

      if (xTrust) {
        const m = 1 / xTrust;
        xr = ((a00 ? src[p00]! : 0) + (a01 ? src[p01]! : 0)) * m;
        xg = ((a00 ? src[p00 + 1]! : 0) + (a01 ? src[p01 + 1]! : 0)) * m;
        xb = ((a00 ? src[p00 + 2]! : 0) + (a01 ? src[p01 + 2]! : 0)) * m;
      }

      // Width pass on source row 1.
      let yr = 0;
      let yg = 0;
      let yb = 0;
      const ya = (a10 + a11) * 0.5;
      const yTrust = (a10 ? 1 : 0) + (a11 ? 1 : 0);

      if (yTrust) {
        const m = 1 / yTrust;
        yr = ((a10 ? src[p10]! : 0) + (a11 ? src[p11]! : 0)) * m;
        yg = ((a10 ? src[p10 + 1]! : 0) + (a11 ? src[p11 + 1]! : 0)) * m;
        yb = ((a10 ? src[p10 + 2]! : 0) + (a11 ? src[p11 + 2]! : 0)) * m;
      }

      // Height pass: average the two width-pass rows, again ignoring colour
      // from fully transparent rows.
      const trust = (xa ? 1 : 0) + (ya ? 1 : 0);
      const m = trust ? 1 / trust : 0;

      out[o] = Math.round(((xa ? xr : 0) + (ya ? yr : 0)) * m);
      out[o + 1] = Math.round(((xa ? xg : 0) + (ya ? yg : 0)) * m);
      out[o + 2] = Math.round(((xa ? xb : 0) + (ya ? yb : 0)) * m);
      out[o + 3] = Math.round((xa + ya) * 0.5);
    }
  }

  return { data: out, width: targetWidth, height: targetHeight };
}

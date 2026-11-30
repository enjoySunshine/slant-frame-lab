import { describe, expect, test } from "vitest";
import { createHash } from "node:crypto";
import { clone } from "@jimp/utils";
import { composite } from "@jimp/core";
import { getTestImagePath } from "@jimp/test-utils";

import { Jimp } from "./index.js";
import { methods as resizeMethods } from "@jimp/plugin-resize";
import { methods as cropMethods } from "@jimp/plugin-crop";

type Image = ReturnType<typeof Jimp.fromBitmap>;

function pixel(image: Image, x: number, y: number) {
  return image.bitmap.data
    .readUInt32BE((y * image.bitmap.width + x) << 2)
    .toString(16)
    .padStart(8, "0");
}

/**
 * Independent reference implementation of the original generic arbitrary
 * (bicubic-resize) rotate: pad the image into a square, rotate with nearest
 * neighbour sampling, then crop to the final frame.
 */
function genericRotate(image: Image, deg: number) {
  const rad = (deg * Math.PI) / 180;
  const cosine = Math.cos(rad);
  const sine = Math.sin(rad);
  const width = image.bitmap.width;
  const height = image.bitmap.height;

  let w = Math.ceil(Math.abs(width * cosine) + Math.abs(height * sine)) + 1;
  let h = Math.ceil(Math.abs(width * sine) + Math.abs(height * cosine)) + 1;
  if (w % 2 !== 0) w++;
  if (h % 2 !== 0) h++;

  const source = clone(image);
  image.scan((_, __, idx) => {
    image.bitmap.data.writeUInt32BE(image.background, idx);
  });

  const max = Math.max(w, h, width, height);
  const padded = resizeMethods.resize(image, { h: max, w: max });
  const result = composite(
    padded,
    source,
    padded.bitmap.width / 2 - source.bitmap.width / 2,
    padded.bitmap.height / 2 - source.bitmap.height / 2
  );

  const bW = result.bitmap.width;
  const bH = result.bitmap.height;
  const dst = Buffer.alloc(result.bitmap.data.length);

  for (let y = 1; y <= bH; y++) {
    for (let x = 1; x <= bW; x++) {
      const cartesianX = x - bW / 2;
      const cartesianY = y - bH / 2;
      const sourceX = cosine * cartesianX - sine * cartesianY + bW / 2 + 0.5;
      const sourceY = cosine * cartesianY + sine * cartesianX + bH / 2 + 0.5;
      const dstIdx = (bW * (y - 1) + x - 1) << 2;

      if (sourceX >= 0 && sourceX < bW && sourceY >= 0 && sourceY < bH) {
        const srcIdx = ((bW * (sourceY | 0) + sourceX) | 0) << 2;
        dst.writeUInt32BE(result.bitmap.data.readUInt32BE(srcIdx), dstIdx);
      } else {
        dst.writeUInt32BE(result.background, dstIdx);
      }
    }
  }

  result.bitmap.data = dst;

  return cropMethods.crop(result, {
    x: Math.max(bW / 2 - w / 2, 0),
    y: Math.max(bH / 2 - h / 2, 0),
    w,
    h,
  });
}

/**
 * The ordered hand-off is a 2376x1408 photograph rotated 15 degrees into a
 * 2662x1976 frame. These are the exact pixels the client signed off on; the
 * optimised rotate path must reproduce them bit-for-bit.
 */
describe("Rotate hands.jpg by 15 degrees", () => {
  test("keeps the signed off pixels", async () => {
    const image = await Jimp.read(getTestImagePath("hands.jpg")).then((img) =>
      img.rotate(15)
    );

    expect(image.bitmap.width).toBe(2662);
    expect(image.bitmap.height).toBe(1976);

    const expected: [number, number, string][] = [
      [800, 400, "f5ffffff"],
      [1200, 600, "4a4c4cff"],
      [1800, 900, "e1e7e7ff"],
      [1331, 400, "e8f0efff"],
      [600, 1500, "f6f9fcff"],
    ];

    for (const [x, y, color] of expected) {
      expect(pixel(image, x, y)).toBe(color);
    }
  });

  test("matches the generic implementation for every pixel", async () => {
    const source = await Jimp.read(getTestImagePath("hands.jpg"));

    const fast = source.clone().rotate(15);
    const reference = genericRotate(source.clone(), 15);

    expect(fast.bitmap.width).toBe(reference.bitmap.width);
    expect(fast.bitmap.height).toBe(reference.bitmap.height);
    // Hash instead of comparing the multi-megabyte buffers directly so a
    // failure does not try to render a diff of the whole image.
    expect(createHash("sha1").update(fast.bitmap.data).digest("hex")).toBe(
      createHash("sha1").update(reference.bitmap.data).digest("hex")
    );
  });
});

/**
 * The low-resolution proof is a 1188x704 half size of the same photograph.
 */
describe("Resize hands.jpg to half size", () => {
  test("keeps the signed off pixels", async () => {
    const image = await Jimp.read(getTestImagePath("hands.jpg")).then((img) =>
      img.resize({ w: 1188, h: 704 })
    );

    expect(image.bitmap.width).toBe(1188);
    expect(image.bitmap.height).toBe(704);

    const expected: [number, number, string][] = [
      [20, 20, "f7fdfdff"],
      [200, 100, "f8ffffff"],
      [594, 352, "eaf6f4ff"],
      [900, 500, "dce2e2ff"],
      [1100, 680, "dfe1e2ff"],
    ];

    for (const [x, y, color] of expected) {
      expect(pixel(image, x, y)).toBe(color);
    }
  });
});

/**
 * The straighten route is a 90 degree turn into a 1408x2376 frame.
 */
describe("Rotate hands.jpg by 90 degrees", () => {
  test("keeps the signed off pixels", async () => {
    const image = await Jimp.read(getTestImagePath("hands.jpg")).then((img) =>
      img.rotate(90)
    );

    expect(image.bitmap.width).toBe(1408);
    expect(image.bitmap.height).toBe(2376);

    expect(pixel(image, 0, 0)).toBe("e0e0e0ff");
    expect(pixel(image, 1407, 0)).toBe("d8dadaff");
    expect(pixel(image, 0, 2375)).toBe("fcffffff");
  });
});

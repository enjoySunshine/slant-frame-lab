import { ResizeStrategy, methods as resizeMethods } from "@jimp/plugin-resize";
import { JimpClass } from "@jimp/types";
import { clone, limit255 } from "@jimp/utils";
import { composite } from "@jimp/core";
import { methods as cropMethods } from "@jimp/plugin-crop";
import { z } from "zod";

const RotateOptionsSchema = z.union([
  z.number(),
  z.object({
    /** the number of degrees to rotate the image by */
    deg: z.number(),
    /** resize mode or a boolean, if false then the width and height of the image will not be changed */
    mode: z.union([z.boolean(), z.nativeEnum(ResizeStrategy)]).optional(),
  }),
]);

export type RotateOptions = z.infer<typeof RotateOptionsSchema>;

/** function to translate the x, y coordinate to the index of the pixel in the buffer */
function createIdxTranslationFunction(w: number) {
  return function (x: number, y: number) {
    return (y * w + x) << 2;
  };
}

/**
 * Rotates an image counter-clockwise by multiple of 90 degrees. NB: 'this' must be a Jimp object.
 *
 * This function is based on matrix rotation. Check this to get an initial idea how it works: https://stackoverflow.com/a/8664879/10561909
 *
 * @param deg the number of degrees to rotate the image by, it should be a multiple of 90
 */
function matrixRotate<I extends JimpClass>(image: I, deg: number) {
  if (Math.abs(deg) % 90 !== 0) {
    throw new Error("Unsupported matrix rotation degree");
  }

  const w = image.bitmap.width;
  const h = image.bitmap.height;

  // decide which rotation angle to use
  let angle;

  switch (deg) {
    // 90 degree & -270 degree are same
    case 90:
    case -270:
      angle = 90;
      break;

    case 180:
    case -180:
      angle = 180;
      break;

    case 270:
    case -90:
      angle = -90;
      break;

    default:
      throw new Error("Unsupported matrix rotation degree");
  }
  // After this switch block, angle will be 90, 180 or -90

  // calculate the new width and height
  const nW = angle === 180 ? w : h;
  const nH = angle === 180 ? h : w;

  const dstBuffer = Buffer.alloc(image.bitmap.data.length);

  const srcIdxFunction = createIdxTranslationFunction(w);
  const dstIdxFunction = createIdxTranslationFunction(nW);

  for (let x = 0; x < w; x++) {
    for (let y = 0; y < h; y++) {
      const srcIdx = srcIdxFunction(x, y);
      const pixelRGBA = image.bitmap.data.readUInt32BE(srcIdx);

      let dstIdx;
      switch (angle) {
        case 90:
          dstIdx = dstIdxFunction(y, w - x - 1);
          break;
        case -90:
          dstIdx = dstIdxFunction(h - y - 1, x);
          break;
        case 180:
          dstIdx = dstIdxFunction(w - x - 1, h - y - 1);
          break;
        default:
          throw new Error("Unsupported matrix rotation angle");
      }

      dstBuffer.writeUInt32BE(pixelRGBA, dstIdx);
    }
  }

  image.bitmap.data = dstBuffer;
  image.bitmap.width = nW;
  image.bitmap.height = nH;
}

function createTranslationFunction(deltaX: number, deltaY: number) {
  return function (x: number, y: number) {
    return {
      x: x + deltaX,
      y: y + deltaY,
    };
  };
}

/**
 * Compose a source pixel over a solid background with Source Over blending.
 *
 * The generic `composite` implementation converts every channel to a 0–1
 * float, blends, and converts back. For the rotate path the destination is
 * always a single solid background colour, so the result depends only on the
 * 256 alpha values and 256 colour values of the source pixel. Pre-computing
 * those results in a lookup table gives exactly the same bytes as the generic
 * path (same operations and same rounding) without the per-pixel float work.
 */
function createCompositeLUT(background: number) {
  background >>>= 0;
  const destA = (background & 0xff) / 255;
  const destB = ((background >>> 8) & 0xff) / 255;
  const destG = ((background >>> 16) & 0xff) / 255;
  const destR = ((background >>> 24) & 0xff) / 255;

  const red = new Uint8Array(65536);
  const green = new Uint8Array(65536);
  const blue = new Uint8Array(65536);
  const alpha = new Uint8Array(256);

  for (let srcA = 0; srcA < 256; srcA++) {
    const a = srcA / 255;
    const outA = destA + a - destA * a;
    alpha[srcA] = limit255(outA * 255);

    for (let srcC = 0; srcC < 256; srcC++) {
      const c = srcC / 255;
      const index = (srcA << 8) | srcC;
      // Keep the exact operation order of `srcOver` in composite-modes so
      // the float rounding matches bit-for-bit.
      red[index] = limit255(((c * a + destR * destA * (1 - a)) / outA) * 255);
      green[index] = limit255(
        ((c * a + destG * destA * (1 - a)) / outA) * 255
      );
      blue[index] = limit255(((c * a + destB * destA * (1 - a)) / outA) * 255);
    }
  }

  return { red, green, blue, alpha };
}

/**
 * Fast path for the default (bilinear) resize mode of `advancedRotate`.
 *
 * Instead of materialising the padded square intermediate image and then
 * rotating and cropping it, this samples the source image directly for every
 * output pixel and composites it over the background inline. The coordinate
 * arithmetic is kept exactly as in the generic loop so the output is
 * byte-for-byte identical.
 */
function advancedRotateResize<I extends JimpClass>(image: I, deg: number) {
  const rad = (deg * Math.PI) / 180;
  const cosine = Math.cos(rad);
  const sine = Math.sin(rad);

  const width = image.bitmap.width;
  const height = image.bitmap.height;

  let w =
    Math.ceil(Math.abs(width * cosine) + Math.abs(height * sine)) + 1;
  let h =
    Math.ceil(Math.abs(width * sine) + Math.abs(height * cosine)) + 1;

  // Ensure destination to have even size to a better result.
  if (w % 2 !== 0) {
    w++;
  }

  if (h % 2 !== 0) {
    h++;
  }

  const max = Math.max(w, h, width, height);
  const bW = max;
  const bH = max;

  // Position of the source image inside the padded square.
  const sourceX = Math.round(bW / 2 - width / 2);
  const sourceY = Math.round(bH / 2 - height / 2);

  // Crop window inside the padded square.
  const cropX = Math.round(Math.max(bW / 2 - w / 2, 0));
  const cropY = Math.round(Math.max(bH / 2 - h / 2, 0));

  const background = image.background >>> 0;
  const bgR = (background >>> 24) & 0xff;
  const bgG = (background >>> 16) & 0xff;
  const bgB = (background >>> 8) & 0xff;
  const bgA = background & 0xff;
  // A fully transparent background means an opaque source pixel composites
  // to itself exactly, so the common fully-opaque case needs no lookup at
  // all. Build the table lazily for the remaining partial-alpha pixels.
  const identityForOpaque = bgA === 0;
  let lut: ReturnType<typeof createCompositeLUT> | undefined;

  const src = image.bitmap.data;
  const dst = Buffer.alloc(w * h * 4);

  for (let dy = 0; dy < h; dy++) {
    const cartesianY = cropY + dy + 1 - bH / 2;
    const dstRow = dy * w;

    for (let dx = 0; dx < w; dx++) {
      const cartesianX = cropX + dx + 1 - bW / 2;
      const sourceXf = cosine * cartesianX - sine * cartesianY + bW / 2 + 0.5;
      const sourceYf = cosine * cartesianY + sine * cartesianX + bH / 2 + 0.5;

      let outR = bgR;
      let outG = bgG;
      let outB = bgB;
      let outA = bgA;

      if (
        sourceXf >= 0 &&
        sourceXf < bW &&
        sourceYf >= 0 &&
        sourceYf < bH
      ) {
        // Combine the coordinates into a single index exactly like the
        // generic loop. This matters: rounding of the combined value can
        // differ from flooring the coordinates independently.
        const pixel = (bW * (sourceYf | 0) + sourceXf) | 0;
        const row = (pixel / bW) | 0;
        const col = pixel - row * bW;
        const srcX = col - sourceX;
        const srcY = row - sourceY;

        if (srcX >= 0 && srcX < width && srcY >= 0 && srcY < height) {
          const idx = (srcY * width + srcX) << 2;
          const srcR = src[idx]!;
          const srcG = src[idx + 1]!;
          const srcB = src[idx + 2]!;
          const srcA = src[idx + 3]!;

          if (identityForOpaque && srcA === 255) {
            outR = srcR;
            outG = srcG;
            outB = srcB;
            outA = 255;
          } else {
            lut ??= createCompositeLUT(background);
            outR = lut.red[(srcA << 8) | srcR]!;
            outG = lut.green[(srcA << 8) | srcG]!;
            outB = lut.blue[(srcA << 8) | srcB]!;
            outA = lut.alpha[srcA]!;
          }
        }
      }

      const dstIdx = (dstRow + dx) << 2;
      dst[dstIdx] = outR;
      dst[dstIdx + 1] = outG;
      dst[dstIdx + 2] = outB;
      dst[dstIdx + 3] = outA;
    }
  }

  image.bitmap.data = dst;
  image.bitmap.width = w;
  image.bitmap.height = h;

  return image;
}

/**
 * Rotates an image counter-clockwise by an arbitrary number of degrees. NB: 'this' must be a Jimp object.
 * @param {number} deg the number of degrees to rotate the image by
 */
function advancedRotate<I extends JimpClass>(
  image: I,
  deg: number,
  mode: boolean | ResizeStrategy
) {
  const rad = (deg * Math.PI) / 180;
  const cosine = Math.cos(rad);
  const sine = Math.sin(rad);

  // the final width and height will change if resize == true
  let w = image.bitmap.width;
  let h = image.bitmap.height;

  if (mode === true || typeof mode === "string") {
    // resize the image to it maximum dimension and blit the existing image
    // onto the center so that when it is rotated the image is kept in bounds

    // http://stackoverflow.com/questions/3231176/how-to-get-size-of-a-rotated-rectangle
    // Plus 1 border pixel to ensure to show all rotated result for some cases.
    w =
      Math.ceil(
        Math.abs(image.bitmap.width * cosine) +
          Math.abs(image.bitmap.height * sine)
      ) + 1;
    h =
      Math.ceil(
        Math.abs(image.bitmap.width * sine) +
          Math.abs(image.bitmap.height * cosine)
      ) + 1;
    // Ensure destination to have even size to a better result.
    if (w % 2 !== 0) {
      w++;
    }

    if (h % 2 !== 0) {
      h++;
    }

    const c = clone(image);

    image.scan((_, __, idx) => {
      image.bitmap.data.writeUInt32BE(image.background, idx);
    });

    const max = Math.max(w, h, image.bitmap.width, image.bitmap.height);
    image = resizeMethods.resize(image, {
      h: max,
      w: max,
      mode: mode === true ? undefined : mode,
    });

    image = composite(
      image,
      c,
      image.bitmap.width / 2 - c.bitmap.width / 2,
      image.bitmap.height / 2 - c.bitmap.height / 2
    );
  }

  const bW = image.bitmap.width;
  const bH = image.bitmap.height;
  const dstBuffer = Buffer.alloc(image.bitmap.data.length);

  const translate2Cartesian = createTranslationFunction(-(bW / 2), -(bH / 2));
  const translate2Screen = createTranslationFunction(
    bW / 2 + 0.5,
    bH / 2 + 0.5
  );

  for (let y = 1; y <= bH; y++) {
    for (let x = 1; x <= bW; x++) {
      const cartesian = translate2Cartesian(x, y);
      const source = translate2Screen(
        cosine * cartesian.x - sine * cartesian.y,
        cosine * cartesian.y + sine * cartesian.x
      );
      const dstIdx = (bW * (y - 1) + x - 1) << 2;

      if (source.x >= 0 && source.x < bW && source.y >= 0 && source.y < bH) {
        const srcIdx = ((bW * (source.y | 0) + source.x) | 0) << 2;
        const pixelRGBA = image.bitmap.data.readUInt32BE(srcIdx);
        dstBuffer.writeUInt32BE(pixelRGBA, dstIdx);
      } else {
        // reset off-image pixels
        dstBuffer.writeUInt32BE(image.background, dstIdx);
      }
    }
  }

  image.bitmap.data = dstBuffer;

  if (mode === true || typeof mode === "string") {
    // now crop the image to the final size
    const x = Math.max(bW / 2 - w / 2, 0);
    const y = Math.max(bH / 2 - h / 2, 0);
    image = cropMethods.crop(image, { x, y, w, h });
  }
}

export const methods = {
  /**
   * Rotates the image counter-clockwise by a number of degrees. By default the width and height of the image will be resized appropriately.
   * @example
   * ```ts
   * import { Jimp } from "jimp";
   *
   * const image = await Jimp.read("test/image.png");
   *
   * image.rotate(90);
   * ```
   */
  rotate<I extends JimpClass>(image: I, options: RotateOptions) {
    const parsed = RotateOptionsSchema.parse(options);
    const actualOptions = typeof parsed === "number" ? { deg: parsed } : parsed;
    const { mode = true } = actualOptions;
    let { deg } = actualOptions;

    // No need to do extra rotation
    deg %= 360;

    // no rotation for 0, 360, -360, 720, -720, ...
    if (deg % 360 === 0) {
      return image;
    }

    // use matrixRotate if the angle is a multiple of 90 degrees (eg: 180 or -90) and resize is allowed or not needed.
    const matrixRotateAllowed =
      deg % 90 === 0 &&
      (mode || image.bitmap.width === image.bitmap.height || deg % 180 === 0);

    if (matrixRotateAllowed) {
      matrixRotate(image, deg);
    } else if (mode === true) {
      advancedRotateResize(image, deg);
    } else {
      advancedRotate(image, deg, mode);
    }

    return image;
  },
};

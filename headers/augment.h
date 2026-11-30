#pragma once

// Data augmentation: small random changes to each training image, so the
// network sees a slightly different version of every photo each epoch. That
// makes memorizing the training set harder and pushes the network to learn
// patterns that also hold for new images.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>

namespace augment {

struct Settings {
  // Chance of mirroring an image left-to-right. A mirrored car is still a car.
  double flip_chance = 0.5;
  // Each image is turned by a random angle between -max_degrees and
  // +max_degrees. Kept small on purpose: an upside-down truck or ship is not
  // a photo the network will ever be tested on.
  double max_degrees = 15.0;
};

// Mirrors and/or turns one image about its centre.
//   in, out: C x H x W numbers (one colour after another), already
//            normalized; in and out must not overlap.
//   degrees: positive turns the picture anticlockwise.
// Pixels that come from outside the original picture (the corners after a
// turn) are set to 0, which after normalization is the average colour.
// Each output pixel blends its four nearest source pixels (bilinear).
inline void transform(const double *in, double *out, size_t C, size_t H,
                      size_t W, bool flip, double degrees) {
  const double pi = 3.14159265358979323846;
  const double rad = degrees * pi / 180.0;
  const double cs = std::cos(rad), sn = std::sin(rad);
  const double cy = (double(H) - 1.0) / 2.0, cx = (double(W) - 1.0) / 2.0;

  for (size_t r = 0; r < H; r++)
    for (size_t c = 0; c < W; c++) {
      // Work backwards: which point of the input lands on output (r, c)?
      // Undo the turn first, then the flip.
      const double dy = double(r) - cy, dx = double(c) - cx;
      double sx = cs * dx - sn * dy + cx;
      const double sy = sn * dx + cs * dy + cy;
      if (flip)
        sx = double(W) - 1.0 - sx;

      const double fx = std::floor(sx), fy = std::floor(sy);
      const double ax = sx - fx, ay = sy - fy;
      const long x0 = long(fx), y0 = long(fy);

      for (size_t ch = 0; ch < C; ch++) {
        const double *img = in + ch * H * W;
        auto at = [&](long y, long x) {
          return (y < 0 || x < 0 || y >= long(H) || x >= long(W))
                     ? 0.0
                     : img[size_t(y) * W + size_t(x)];
        };

        out[(ch * H + r) * W + c] =
            (1 - ay) * ((1 - ax) * at(y0, x0) + ax * at(y0, x0 + 1)) +
            ay * ((1 - ax) * at(y0 + 1, x0) + ax * at(y0 + 1, x0 + 1));
      }
    }
}

// Applies a random flip and a random turn, chosen with rng, to one image.
inline void random(const double *in, double *out, size_t C, size_t H,
                   size_t W, const Settings &s, std::mt19937 &rng) {
  std::uniform_real_distribution<double> unit(0.0, 1.0);
  const bool flip = unit(rng) < s.flip_chance;
  const double degrees = (2.0 * unit(rng) - 1.0) * s.max_degrees;
  transform(in, out, C, H, W, flip, degrees);
}

} // namespace augment

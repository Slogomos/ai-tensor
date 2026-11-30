#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "ai.h"
#include "augment.h"
 
// ---------------------------------------------------------------------------
// CIFAR-10: 32x32 colour photos, each showing one of 10 classes.
// Each .bin file holds 10,000 records of 3,073 bytes:
//   1 byte label (0-9), then 1,024 red, 1,024 green and 1,024 blue bytes
//   (each colour is 32 rows of 32 pixels, starting top-left).
// ---------------------------------------------------------------------------
constexpr uint32_t CHANNELS = 3, SIDE = 32;
constexpr uint32_t PIXELS = CHANNELS * SIDE * SIDE; // 3,072 numbers per image
 
struct Dataset {
  std::vector<uint8_t> X;  // image i is X[i * PIXELS] to X[(i + 1) * PIXELS - 1]
  std::vector<uint32_t> Y; // Y[i] = the class (0-9) image i shows
  size_t size() const { return Y.size(); }
};
 
// A group of images packed into one tensor for the network.
struct Batch {
  AD::Value_T X;           // [n, 3, 32, 32]: n images, 3 colours of 32x32
  std::vector<uint32_t> Y; // the n labels
};
 
// Adds every image in one CIFAR-10 .bin file to d.
void load_cifar_file(const std::string &path, Dataset &d) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  if (!file) {
    std::fprintf(stderr, "Could not open %s\n", path.c_str());
    std::exit(1);
  }
 
  const size_t record = 1 + PIXELS;
  const size_t bytes = size_t(file.tellg());
  if (bytes == 0 || bytes % record != 0) {
    std::fprintf(stderr, "%s is not a CIFAR-10 .bin file\n", path.c_str());
    std::exit(1);
  }
 
  std::vector<uint8_t> raw(bytes);
  file.seekg(0);
  file.read(reinterpret_cast<char *>(raw.data()), bytes);
 
  for (size_t at = 0; at < bytes; at += record) {
    d.Y.push_back(raw[at]);
    d.X.insert(d.X.end(), raw.begin() + at + 1, raw.begin() + at + record);
  }
}
 
// Reads the class names (airplane, automobile, ...), one per line.
std::vector<std::string> load_class_names(const std::string &path) {
  std::ifstream file(path);
  std::vector<std::string> names;
  std::string line;
  while (std::getline(file, line))
    if (!line.empty())
      names.push_back(line);
  return names;
}
 
// The average and spread of each colour across CIFAR-10's training images.
// Shifting every colour to average 0 and spread 1 makes training steadier.
constexpr double MEAN[CHANNELS] = {0.4914, 0.4822, 0.4465};
constexpr double STD[CHANNELS] = {0.2470, 0.2435, 0.2616};
 
// Packs the images at the given row numbers into one batch. With rng, each
// image also gets a random flip and turn (data augmentation); training
// batches pass one, while accuracy checks leave it out so they see the real
// photos.
Batch make_batch(const Dataset &d, const std::vector<size_t> &rows,
                 std::mt19937 *rng = nullptr,
                 const augment::Settings &aug = {}) {
  const uint32_t n = uint32_t(rows.size());
  std::vector<double> pixels(size_t(n) * PIXELS);
  std::vector<double> plain(PIXELS);
 
  Batch b;
  for (size_t k = 0; k < n; k++) {
    const uint8_t *img = &d.X[rows[k] * PIXELS];
    double *out = &pixels[k * PIXELS];
    double *norm = rng ? plain.data() : out;
 
    for (uint32_t i = 0; i < PIXELS; i++) {
      const uint32_t c = i / (SIDE * SIDE); // which colour this byte is
      norm[i] = (img[i] / 255.0 - MEAN[c]) / STD[c];
    }
    if (rng)
      augment::random(norm, out, CHANNELS, SIDE, SIDE, aug, *rng);
 
    b.Y.push_back(d.Y[rows[k]]);
  }
  b.X = AD::Value_T(std::move(pixels), {n, CHANNELS, SIDE, SIDE});
  return b;
}
 
// `count` images in a row, starting at image `first`.
Batch make_batch(const Dataset &d, size_t first, size_t count) {
  std::vector<size_t> rows(count);
  std::iota(rows.begin(), rows.end(), first);
  return make_batch(d, rows);
}
 
// Fraction of the first `limit` images the network labels correctly. Checks
// 250 at a time: the conv layers' outputs for a batch are kept until the
// batch is done, and 250 images keeps that under about 100 MB.
double accuracy(const network &net, const Dataset &d, size_t limit) {
  const size_t n = std::min(limit, d.size());
  const size_t chunk = 250;
  size_t correct = 0;
 
  for (size_t start = 0; start < n; start += chunk) {
    Batch b = make_batch(d, start, std::min<size_t>(chunk, n - start));
    std::vector<uint32_t> guesses = net.prediction(b.X);
    for (size_t i = 0; i < guesses.size(); i++)
      correct += (guesses[i] == b.Y[i]);
  }
  return double(correct) / n;
}
 
// ---------------------------------------------------------------------------
// Training: `epochs` full passes over the training set, in shuffled
// mini-batches, checking accuracy after each pass. The Adam optimizer
// updates the weights after every batch. Every training image gets a random
// flip and turn each time it is used.
// ---------------------------------------------------------------------------
void fit(network &net, AD::Adam &opt, const Dataset &train,
         const Dataset &test, int epochs, size_t batch_size,
         const augment::Settings &aug) {
  std::vector<size_t> order(train.size());
  std::iota(order.begin(), order.end(), 0); // 0, 1, 2, ..., N-1
  std::mt19937 rng(42);
 
  for (int epoch = 1; epoch <= epochs; epoch++) {
    auto started = std::chrono::steady_clock::now();
    std::shuffle(order.begin(), order.end(), rng); // new order every epoch
 
    double total_loss = 0.0;
    for (size_t start = 0; start < order.size(); start += batch_size) {
      size_t end = std::min(start + batch_size, order.size());
      Batch batch = make_batch(train,
                               std::vector<size_t>(order.begin() + start,
                                                   order.begin() + end),
                               &rng, aug);
 
      net.zero_grad();
      total_loss += net.accumulate(batch.X, batch.Y) * (end - start);
      opt.step(); // one weight update per batch (also clears the gradients)
    }
 
    // Train accuracy uses the first 10,000 training images, to save time.
    double train_acc = accuracy(net, train, 10000);
    double test_acc = accuracy(net, test, test.size());
    double seconds = std::chrono::duration<double>(
                         std::chrono::steady_clock::now() - started).count();
 
    std::printf("epoch %2d   train loss %.4f   train acc %5.1f%%   test acc "
                "%5.1f%%   (%.0f s)\n",
                epoch, total_loss / train.size(), 100 * train_acc,
                100 * test_acc, seconds);
    std::fflush(stdout); // show each epoch right away, even when logging to a file
  }
}
 
// Prints a photo as grey text, 32 characters wide by 16 tall. Each character
// covers two pixel rows, because characters are about twice as tall as wide.
void draw(const Dataset &d, size_t i) {
  const char *shades = " .:-=+*#%@";
  const uint8_t *img = &d.X[i * PIXELS];
 
  for (uint32_t r = 0; r < SIDE; r += 2) {
    std::printf("    ");
    for (uint32_t c = 0; c < SIDE; c++) {
      double grey = 0.0;
      for (uint32_t ch = 0; ch < CHANNELS; ch++)
        grey += img[(ch * SIDE + r) * SIDE + c] + img[(ch * SIDE + r + 1) * SIDE + c];
      grey /= 255.0 * CHANNELS * 2; // 0 (black) to 1 (white)
 
      std::printf("%c", shades[int(grey * 9.0 + 0.5)]);
    }
    std::printf("\n");
  }
}
 
int main(int argc, char **argv) {
  std::string dir = argc > 1 ? argv[1] : "data/cifar-10-batches-bin";
 
  srand(42); // same starting weights every run
 
  // 1) Load the data: 5 training files of 10,000 images, and 1 test file
  Dataset train, test;
  for (int i = 1; i <= 5; i++)
    load_cifar_file(dir + "/data_batch_" + std::to_string(i) + ".bin", train);
  load_cifar_file(dir + "/test_batch.bin", test);
  std::vector<std::string> names = load_class_names(dir + "/batches.meta.txt");
 
  std::printf("Loaded %zu training images and %zu test images\n\n",
              train.size(), test.size());
 
  // 2) Build the network. Three 3x3 convolution layers, each followed by ReLU:
  //      [3, 32, 32] -> 16 filters, stride 1 -> [16, 32, 32]
  //                  -> 32 filters, stride 2 -> [32, 16, 16]
  //                  -> 64 filters, stride 2 -> [64,  8,  8]
  //    then one fully connected layer from those 4,096 numbers to 10 scores.
  //    The stride-2 layers shrink the image, so later filters look at
  //    bigger areas of the photo.
  //    (The old fully connected network is still available as
  //    network net({PIXELS, 256, 128, 10});)
  network net(CHANNELS, SIDE, SIDE,
              {{/*filters=*/16, /*kernel=*/3, /*stride=*/1, /*pad=*/1},
               {32, 3, 2, 1},
               {64, 3, 2, 1}},
              /*dense=*/{10});
 
  // 3) Train it with Adam, flipping half the training images and turning
  //    each by up to 15 degrees.
  augment::Settings aug;
  aug.flip_chance = 0.5;
  aug.max_degrees = 15.0;
 
  AD::Adam opt(net.parameters(), /*lr=*/1e-3);
  fit(net, opt, train, test, /*epochs=*/10, /*batch_size=*/32, aug);
 
  // 4) Use it: ask the trained network about a few test images
  for (size_t i : {0, 1, 2}) {
    Batch one = make_batch(test, i, 1); // a batch of one image: [1, 3, 32, 32]
 
    AD::Value_T probs = AD::softmax(net.run(one.X)); // scores -> probabilities
    uint32_t guess = net.prediction(one.X)[0];
 
    std::printf("\nTest image %zu:\n", i);
    draw(test, i);
    std::printf("    network says %s (%.1f%% sure), it is a %s\n",
                names[guess].c_str(), 100 * probs.data()[guess],
                names[test.Y[i]].c_str());
  }
}


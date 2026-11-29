#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>
#include "ai.h"

// ---------------------------------------------------------------------------
// A dataset: one row of pixels per image, plus the digit each image shows
// ---------------------------------------------------------------------------
struct Dataset {
  std::vector<std::vector<double>> X; // X[i] = the 64 pixels of image i
  std::vector<uint32_t> Y;            // Y[i] = the digit (0-9) image i shows
};

// A group of images packed into one tensor for the network.
struct Batch {
  AD::Value_T X;           // [n, 64], one image per row
  std::vector<uint32_t> Y; // the n labels
};
 
// Reads a CSV with no header: column 1 is the label, the rest are pixels.
Dataset load_csv(const std::string &path) {
  std::ifstream file(path);
  if (!file) {
    std::fprintf(stderr, "Could not open %s\n", path.c_str());
    std::exit(1);
  }
 
  Dataset d;
  std::string line, cell;
  while (std::getline(file, line)) {
    if (line.empty())
      continue;
    std::stringstream row(line);
 
    std::getline(row, cell, ','); // first column -> label
    d.Y.push_back((uint32_t)std::stod(cell));
 
    std::vector<double> pixels; // remaining columns -> pixels
    while (std::getline(row, cell, ','))
      pixels.push_back(std::stod(cell));
    d.X.push_back(pixels);
  }
  return d;
}
 
// Packs the images at the given row numbers into one batch.
Batch make_batch(const Dataset &d, const std::vector<size_t> &rows) {
  const uint32_t n = uint32_t(rows.size());
  const uint32_t pixels_per_image = uint32_t(d.X[rows[0]].size());

  std::vector<double> pixels;
  pixels.reserve(size_t(n) * pixels_per_image);

  Batch b;
  for (size_t r : rows) {
    pixels.insert(pixels.end(), d.X[r].begin(), d.X[r].end());
    b.Y.push_back(d.Y[r]);
  }
  b.X = AD::Value_T(std::move(pixels), {n, pixels_per_image});
  return b;
}

// Every image in the dataset as one batch.
Batch make_batch(const Dataset &d) {
  std::vector<size_t> rows(d.X.size());
  std::iota(rows.begin(), rows.end(), 0);
  return make_batch(d, rows);
}

// Fraction of images the network labels correctly (all in one pass).
double accuracy(const network &net, const Batch &all) {
  std::vector<uint32_t> guesses = net.prediction(all.X);
  size_t correct = 0;
  for (size_t i = 0; i < guesses.size(); i++)
    correct += (guesses[i] == all.Y[i]);
  return double(correct) / guesses.size();
}
 
// ---------------------------------------------------------------------------
// Training: `epochs` full passes over the training set, in shuffled
// mini-batches, checking test accuracy after each pass.
// ---------------------------------------------------------------------------
void fit(network &net, const Dataset &train, const Dataset &test, int epochs,
         size_t batch_size, double lr) {
  std::vector<size_t> order(train.X.size());
  std::iota(order.begin(), order.end(), 0); // 0, 1, 2, ..., N-1
  std::mt19937 rng(42);

  const Batch all_train = make_batch(train); // for measuring accuracy
  const Batch all_test = make_batch(test);
 
  for (int epoch = 1; epoch <= epochs; epoch++) {
    std::shuffle(order.begin(), order.end(), rng); // new order every epoch
 
    double total_loss = 0.0;
    for (size_t start = 0; start < order.size(); start += batch_size) {
      size_t end = std::min(start + batch_size, order.size());
      Batch batch = make_batch(train, std::vector<size_t>(order.begin() + start,
                                                          order.begin() + end));
 
      net.zero_grad();
      total_loss += net.accumulate(batch.X, batch.Y) * (end - start);
      net.step(lr); // one weight update per batch
    }
 
    std::printf("epoch %2d   train loss %.4f   train acc %5.1f%%   test acc %5.1f%%\n",
                epoch, total_loss / train.X.size(), 100 * accuracy(net, all_train),
                100 * accuracy(net, all_test));
  }
}
 
// Prints an 8x8 image as text so you can see the digit.
void draw(const std::vector<double> &img) {
  const char *shades = " .:-=+*#%@";
  for (int r = 0; r < 8; r++) {
    std::printf("    ");
    for (int c = 0; c < 8; c++) {
      int s = (int)(img[r * 8 + c] * 9.0 + 0.5);
      std::printf("%c%c", shades[s], shades[s]);
    }
    std::printf("\n");
  }
}
 
int main(int argc, char **argv) {
  std::string train_path = argc > 1 ? argv[1] : "data/digits_train.csv";
  std::string test_path = argc > 2 ? argv[2] : "data/digits_test.csv";
 
  srand(42); // same starting weights every run
 
  // 1) Load the data
  Dataset train = load_csv(train_path);
  Dataset test = load_csv(test_path);
  std::printf("Loaded %zu training images and %zu test images\n\n",
              train.X.size(), test.X.size());
 
  // 2) Build the network: 64 pixels in -> 32 hidden -> 10 outputs (one per digit)
  network net({64, 32, 16, 10});
 
  // 3) Train it
  fit(net, train, test, /*epochs=*/20, /*batch_size=*/16, /*lr=*/0.05);
 
  // 4) Use it: ask the trained network about a few test images
  for (size_t i : {0, 1, 2}) {
    const std::vector<double> &img = test.X[i];
 
    Batch one = make_batch(test, {i}); // a batch of one image: [1, 64]

    AD::Value_T probs = AD::softmax(net.run(one.X)); // scores -> probabilities
    uint32_t guess = net.prediction(one.X)[0];
 
    std::printf("\nTest image %zu:\n", i);
    draw(img);
    std::printf("    network says %u (%.1f%% sure), true label is %u\n", guess,
                100 * probs.data()[guess], test.Y[i]);
  }
}

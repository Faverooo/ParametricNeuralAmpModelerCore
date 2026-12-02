#include <iostream>
#include <charconv>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>

#include "NAM/dsp.h"
#include "NAM/get_dsp.h"

using std::chrono::duration;
using std::chrono::duration_cast;
using std::chrono::high_resolution_clock;
using std::chrono::microseconds;

bool parse_positive_int(const char* text, int& value)
{
  const auto* end = text + std::strlen(text);
  const auto result = std::from_chars(text, end, value);
  return result.ec == std::errc{} && result.ptr == end && value > 0;
}

/* A version of benchmodel that accepts an arbitrary buffer size between 1 and 4096.
 * Useful for testing the effect of smaller/larger buffers on performance.
 */

int main(int argc, char* argv[])
{
  if (argc < 3)
  {
    std::cerr << "Usage: benchmodel_bufsize <model_path> <buffer_size> [num_iterations] [--no-fast-tanh]\n";
    exit(1);
  }

  const char* modelPath = argv[1];
  int bufferSize = 0;
  if (!parse_positive_int(argv[2], bufferSize) || bufferSize > 4096)
  {
    std::cerr << "Buffer size must be between 1 and 4096\n";
    return 1;
  }
  int numIterations = 5;
  bool hasIterations = false;
  bool useFastTanh = true;

  for (int i = 3; i < argc; i++)
  {
    if (std::strcmp(argv[i], "--no-fast-tanh") == 0)
      useFastTanh = false;
    else
    {
      if (hasIterations || !parse_positive_int(argv[i], numIterations))
      {
        std::cerr << "Provide a single positive integer for the number of iterations\n";
        return 1;
      }
      hasIterations = true;
    }
  }

  if (useFastTanh)
    nam::activations::Activation::enable_fast_tanh();
  else
    nam::activations::Activation::disable_fast_tanh();

  std::unique_ptr<nam::DSP> model;
  model = nam::get_dsp(std::filesystem::path(modelPath));

  if (model == nullptr)
  {
    std::cerr << "Failed to load model\n";
    exit(1);
  }

  const auto modelSampleRate = model->GetExpectedSampleRate();
  model->Reset(modelSampleRate > 0 ? modelSampleRate : 48000.0, bufferSize);

  // Process 2 seconds of audio
  const size_t totalSamples = 48000 * 2;
  const size_t numBuffers = totalSamples / bufferSize;

  // Allocate multi-channel buffers
  const int in_channels = model->NumInputChannels();
  const int out_channels = model->NumOutputChannels();

  std::vector<std::vector<double>> inputBuffers(in_channels);
  std::vector<std::vector<double>> outputBuffers(out_channels);
  std::vector<double*> inputPtrs(in_channels);
  std::vector<double*> outputPtrs(out_channels);

  for (int ch = 0; ch < in_channels; ch++)
  {
    inputBuffers[ch].resize(bufferSize, 0.0);
    inputPtrs[ch] = inputBuffers[ch].data();
  }
  for (int ch = 0; ch < out_channels; ch++)
  {
    outputBuffers[ch].resize(bufferSize, 0.0);
    outputPtrs[ch] = outputBuffers[ch].data();
  }

  // Warm-up run
  for (size_t i = 0; i < numBuffers; i++)
  {
    model->process(inputPtrs.data(), outputPtrs.data(), bufferSize);
  }

  // Timed runs
  double totalMicroseconds = 0.0;
  for (int iter = 0; iter < numIterations; iter++)
  {
    auto t1 = high_resolution_clock::now();
    for (size_t i = 0; i < numBuffers; i++)
    {
      model->process(inputPtrs.data(), outputPtrs.data(), bufferSize);
    }
    auto t2 = high_resolution_clock::now();
    duration<double, std::micro> us_double = t2 - t1;
    totalMicroseconds += us_double.count();
  }

  double avgMicroseconds = totalMicroseconds / numIterations;

  // Output format: buffer_size,avg_microseconds
  std::cout << bufferSize << "," << avgMicroseconds << std::endl;

  return 0;
}

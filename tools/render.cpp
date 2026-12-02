#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include "NAM/dsp.h"
#include "NAM/get_dsp.h"
#include "NAM/slimmable.h"
#include "wav.h"

namespace
{
// Write interleaved 32-bit float WAV data (IEEE float format 3).
bool SaveWavFloat32(const char* fileName, const std::vector<float>& samples, uint16_t numChannels, uint32_t sampleRate)
{
  std::ofstream out(fileName, std::ios::binary);
  if (!out.is_open())
  {
    std::cerr << "Error: Failed to open output file " << fileName << "\n";
    return false;
  }

  const uint32_t dataSize = static_cast<uint32_t>(samples.size() * sizeof(float));
  const uint32_t chunkSize = 36 + dataSize;

  // RIFF header
  out.write("RIFF", 4);
  out.write(reinterpret_cast<const char*>(&chunkSize), 4);
  out.write("WAVE", 4);

  // fmt chunk (16 bytes for PCM/IEEE)
  const uint32_t fmtSize = 16;
  out.write("fmt ", 4);
  out.write(reinterpret_cast<const char*>(&fmtSize), 4);
  const uint16_t audioFormat = 3; // IEEE float
  out.write(reinterpret_cast<const char*>(&audioFormat), 2);
  out.write(reinterpret_cast<const char*>(&numChannels), 2);
  out.write(reinterpret_cast<const char*>(&sampleRate), 4);
  const uint16_t blockAlign = static_cast<uint16_t>(sizeof(float) * numChannels);
  const uint32_t byteRate = sampleRate * blockAlign;
  out.write(reinterpret_cast<const char*>(&byteRate), 4);
  out.write(reinterpret_cast<const char*>(&blockAlign), 2);
  const uint16_t bitsPerSample = 32;
  out.write(reinterpret_cast<const char*>(&bitsPerSample), 2);

  // data chunk
  out.write("data", 4);
  out.write(reinterpret_cast<const char*>(&dataSize), 4);
  out.write(reinterpret_cast<const char*>(samples.data()), dataSize);

  out.close();
  return out.good();
}

} // namespace

int main(int argc, char* argv[])
{
  // Parse optional --slim <value> from the arguments
  double slimValue = -1.0;
  bool hasSlim = false;
  std::vector<char*> positionalArgs;
  positionalArgs.push_back(argv[0]);

  for (int i = 1; i < argc; i++)
  {
    std::string arg(argv[i]);
    if (arg == "--slim")
    {
      if (i + 1 >= argc)
      {
        std::cerr << "Error: --slim requires a value between 0.0 and 1.0\n";
        return 1;
      }
      char* end = nullptr;
      slimValue = std::strtod(argv[i + 1], &end);
      if (end == argv[i + 1] || *end != '\0' || !std::isfinite(slimValue) || slimValue < 0.0 || slimValue > 1.0)
      {
        std::cerr << "Error: --slim value must be a number between 0.0 and 1.0\n";
        return 1;
      }
      hasSlim = true;
      i++; // skip the value
    }
    else
    {
      positionalArgs.push_back(argv[i]);
    }
  }

  if (positionalArgs.size() < 3 || positionalArgs.size() > 4)
  {
    std::cerr << "Usage: render [--slim <0.0-1.0>] <model.nam> <input.wav> [output.wav]\n";
    return 1;
  }

  const char* modelPath = positionalArgs[1];
  const char* inputPath = positionalArgs[2];
  const char* outputPath = (positionalArgs.size() >= 4) ? positionalArgs[3] : "output.wav";

  std::cerr << "Loading model [" << modelPath << "]\n";
  auto model = nam::get_dsp(std::filesystem::path(modelPath));
  if (!model)
  {
    std::cerr << "Failed to load model\n";
    return 1;
  }
  std::cerr << "Model loaded successfully\n";

  if (hasSlim)
  {
    auto* slimmable = dynamic_cast<nam::SlimmableModel*>(model.get());
    if (!slimmable)
    {
      std::cerr << "Error: --slim requires a model that implements the SlimmableModel interface\n";
      return 1;
    }
    std::cerr << "Setting slimmable size to " << slimValue << "\n";
    slimmable->SetSlimmableSize(slimValue);
  }

  std::vector<float> inputAudio;
  double inputSampleRate = 0.0;
  auto loadResult = dsp::wav::Load(inputPath, inputAudio, inputSampleRate);
  if (loadResult != dsp::wav::LoadReturnCode::SUCCESS)
  {
    std::cerr << "Failed to load input WAV: " << dsp::wav::GetMsgForLoadReturnCode(loadResult) << "\n";
    return 1;
  }

  const double expectedRate = model->GetExpectedSampleRate();
  if (expectedRate > 0 && !model->SupportsArbitrarySampleRate() && std::abs(inputSampleRate - expectedRate) > 0.5)
  {
    std::cerr << "Error: Input WAV sample rate (" << inputSampleRate << " Hz) does not match model expected rate ("
              << expectedRate << " Hz)\n";
    return 1;
  }

  const double sampleRate = inputSampleRate;

  const int inChannels = model->NumInputChannels();
  const int outChannels = model->NumOutputChannels();

  if (inChannels != 1)
  {
    std::cerr << "Error: render tool currently supports mono input only (model has " << inChannels
              << " input channels)\n";
    return 1;
  }
  const auto bytesPerFrame = sizeof(float) * static_cast<size_t>(outChannels);
  constexpr auto riffLimit = std::numeric_limits<uint32_t>::max();
  if (outChannels <= 0 || bytesPerFrame > std::numeric_limits<uint16_t>::max()
      || !(sampleRate >= 1.0 && sampleRate <= riffLimit / bytesPerFrame)
      || inputAudio.size() > (riffLimit - 36) / bytesPerFrame)
  {
    std::cerr << "Error: output does not fit in a 32-bit float WAV file\n";
    return 1;
  }

  const int bufferSize = 64;
  model->Reset(sampleRate, bufferSize);

  std::vector<std::vector<NAM_SAMPLE>> inputBuffers(inChannels);
  std::vector<std::vector<NAM_SAMPLE>> outputBuffers(outChannels);
  std::vector<NAM_SAMPLE*> inputPtrs(inChannels);
  std::vector<NAM_SAMPLE*> outputPtrs(outChannels);

  for (int ch = 0; ch < inChannels; ch++)
  {
    inputBuffers[ch].resize(bufferSize, 0.0);
    inputPtrs[ch] = inputBuffers[ch].data();
  }
  for (int ch = 0; ch < outChannels; ch++)
  {
    outputBuffers[ch].resize(bufferSize, 0.0);
    outputPtrs[ch] = outputBuffers[ch].data();
  }

  std::vector<float> outputAudio;
  outputAudio.reserve(static_cast<size_t>(outChannels) * inputAudio.size());

  size_t readPos = 0;
  const size_t totalSamples = inputAudio.size();

  while (readPos < totalSamples)
  {
    const size_t toRead = std::min(static_cast<size_t>(bufferSize), totalSamples - readPos);

    for (size_t i = 0; i < toRead; i++)
      inputBuffers[0][i] = static_cast<NAM_SAMPLE>(inputAudio[readPos + i]);
    for (size_t i = toRead; i < static_cast<size_t>(bufferSize); i++)
      inputBuffers[0][i] = 0;

    model->process(inputPtrs.data(), outputPtrs.data(), static_cast<int>(toRead));

    for (size_t i = 0; i < toRead; i++)
      for (const auto& channel : outputBuffers)
        outputAudio.push_back(static_cast<float>(channel[i]));

    readPos += toRead;
  }

  if (!SaveWavFloat32(outputPath, outputAudio, static_cast<uint16_t>(outChannels), static_cast<uint32_t>(sampleRate)))
  {
    return 1;
  }

  std::cerr << "Wrote " << outputAudio.size() << " samples to " << outputPath << "\n";
  return 0;
}

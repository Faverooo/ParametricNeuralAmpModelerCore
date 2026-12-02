#include "NAM/get_dsp.h"
#include "NAM/pnam.h"

#include <array>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace
{
void check(bool result, const char* message)
{
  if (!result)
    throw std::runtime_error(message);
}

std::array<NAM_SAMPLE, 128> render(nam::DSP& dsp)
{
  std::array<NAM_SAMPLE, 128> input{}, output{};
  for (size_t i = 0; i < input.size(); ++i)
    input[i] = NAM_SAMPLE(0.1 * std::sin(0.17 * double(i)));

  dsp.Reset(48000, 64);
  for (size_t offset = 0; offset < input.size(); offset += 64)
  {
    auto* in = input.data() + offset;
    auto* out = output.data() + offset;
    dsp.process(&in, &out, 64);
  }
  return output;
}
} // namespace

int main(int argc, char** argv)
{
  try
  {
    check(argc == 3, "Usage: test_pnam example.nam temporary.pnam");
    std::ifstream input(argv[1]);
    const auto base = nlohmann::json::parse(input);
    nlohmann::json layers = nlohmann::json::array();
    for (const auto& group : base.at("config").at("layers"))
    {
      const size_t channels = group.at("channels");
      const std::vector<std::vector<float>> scale(channels, {0.25f});
      const std::vector<std::vector<float>> shift(channels, {0.2f});
      const std::vector<float> bias(channels, 0.0f);
      for (size_t i = 0; i < group.at("dilations").size(); ++i)
        layers.push_back({{"scale", scale}, {"shift", shift}, {"bias", bias}});
    }

    const nlohmann::json controls = nlohmann::json::array(
      {{{"id", "gain"}, {"label", "Gain"}, {"min", 2}, {"max", 10}, {"default", 2}, {"model_min", 0}, {"model_max", 1}}});
    const nlohmann::json document = {{"format", "pnam"}, {"version", 1}, {"amplifier", "CI amp"},
                                    {"controls", controls}, {"base_nam", base}, {"film_linear", layers}, {"output_trim_db", 6.0}};
    {
      std::ofstream output(argv[2]);
      check(bool(output << document), "Cannot write PNAM test fixture");
    }

    auto model = nam::ParametricModel::Load(argv[2]);
    auto stock = nam::get_dsp(base);
    check(model.Amplifier() == "CI amp" && model.Controls().size() == 1, "Wrong PNAM metadata");
    check(model.OutputTrimDb() == 6.0f, "Incorrect suggested output trim");
    const auto reference = render(*stock);
    const auto initial = render(model.Audio());
    for (size_t i = 0; i < initial.size(); ++i)
      check(std::abs(initial[i] - reference[i]) < 1e-6, "Neutral FiLM differs from stock WaveNet");

    check(!model.SetControls(std::array<float, 1>{11.0f}), "Invalid dial accepted");
    check(model.SetControls(std::array<float, 1>{10.0f}), "Valid dial rejected");
    const auto changed = render(model.Audio());
    double maxDifference = 0;
    for (size_t i = 0; i < changed.size(); ++i)
    {
      check(std::isfinite(changed[i]), "Nonfinite output");
      maxDifference = std::max(maxDifference, double(std::abs(changed[i] - initial[i])));
    }
    check(maxDifference > 1e-5, "FiLM did not affect the output");
    auto fresh = nam::ParametricModel::Load(argv[2]);
    check(fresh.SetControls(std::array<float, 1>{10.0f}), "Valid dial rejected on the fresh model");
    const auto freshRender = render(fresh.Audio());
    for (size_t i = 0; i < changed.size(); ++i)
      check(std::abs(changed[i] - freshRender[i]) < 1e-6, "Reset reused prewarm samples for an earlier dial setting");
    const auto reject = [&](const nlohmann::json& invalid, const char* message)
    {
      {
        std::ofstream output(argv[2]);
        check(bool(output << invalid), "Cannot write invalid PNAM fixture");
      }
      bool rejected = false;
      try { (void) nam::ParametricModel::Load(argv[2]); }
      catch (const std::invalid_argument&) { rejected = true; }
      check(rejected, message);
    };

    auto equivalent = document;
    equivalent["version"] = 1.0;
    {
      std::ofstream output(argv[2]);
      check(bool(output << equivalent), "Cannot write equivalent PNAM version");
    }
    check(nam::ParametricModel::Load(argv[2]).Controls().size() == controls.size(),
          "Equivalent numeric PNAM version rejected");

    auto invalid = document;
    invalid["version"] = 1.5;
    reject(invalid, "Fractional PNAM version accepted");
    invalid["version"] = "1";
    reject(invalid, "String PNAM version accepted");
    invalid["version"] = true;
    reject(invalid, "Boolean PNAM version accepted");
    invalid = document;
    invalid["controls"][0]["min"] = -3.0e38;
    invalid["controls"][0]["max"] = 3.0e38;
    reject(invalid, "Overflowing PNAM control range accepted");
    invalid = document;
    invalid["output_trim_db"] = 25;
    reject(invalid, "Out-of-range PNAM output trim accepted");
    invalid = document;
    invalid["base_nam"]["weights"][0] = 1.0e40;
    reject(invalid, "Base weight outside the finite float range accepted");
    std::cout << "PNAM loader, dial mapping and WaveNet render passed\n";
    return 0;
  }
  catch (const std::exception& error)
  {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

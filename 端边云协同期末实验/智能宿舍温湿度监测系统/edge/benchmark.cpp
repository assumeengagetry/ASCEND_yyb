#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifdef BENCHMARK_ATLAS
#include <arm_neon.h>
#endif

namespace {

struct Reading {
    double temperature;
    double humidity;
};

double csv_number(const std::string& field) {
    std::size_t parsed = 0;
    const double number = std::stod(field, &parsed);
    if (parsed != field.size() || !std::isfinite(number)) {
        throw std::invalid_argument("invalid numeric field");
    }
    return number;
}

std::vector<Reading> read_history(const std::string& path) {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("Cannot open history CSV: " + path);
    }
    const std::string header = "timestamp,temperature_c,humidity_pct";
    std::string line;
    if (!std::getline(input, line) || (line != header && line != header + "\r")) {
        throw std::runtime_error("Expected the CSV header: " + header);
    }

    std::vector<Reading> readings;
    std::size_t line_number = 1;
    while (std::getline(input, line)) {
        ++line_number;
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (line.empty()) {
            continue;
        }
        const auto first = line.find(',');
        const auto second = first == std::string::npos ? first : line.find(',', first + 1);
        try {
            if (first == 0 || second == std::string::npos) {
                throw std::invalid_argument("expected three fields");
            }
            readings.push_back({
                csv_number(line.substr(first + 1, second - first - 1)),
                csv_number(line.substr(second + 1)),
            });
        } catch (const std::logic_error&) {
            throw std::runtime_error("Invalid history CSV record at line " + std::to_string(line_number));
        }
    }
    if (input.bad()) {
        throw std::runtime_error("Error reading history CSV: " + path);
    }
    if (readings.empty()) {
        throw std::runtime_error("The history CSV has no temperature and humidity readings");
    }
    return readings;
}

struct Distribution {
    double minimum = std::numeric_limits<double>::infinity();
    double maximum = -std::numeric_limits<double>::infinity();
    double mean = 0;
    double squared_deviations = 0;

    void add(double value, double count) {
        minimum = std::min(minimum, value);
        maximum = std::max(maximum, value);
        // Welford's update accumulates variance without subtracting large sums.
        const double delta = value - mean;
        mean += delta / count;
        squared_deviations += delta * (value - mean);
    }

    void merge(const Distribution& other, double own_count, double other_count) {
        minimum = std::min(minimum, other.minimum);
        maximum = std::max(maximum, other.maximum);
        const double delta = other.mean - mean;
        const double weight = other_count / (own_count + other_count);
        mean += delta * weight;
        squared_deviations += other.squared_deviations + delta * delta * own_count * weight;
    }
};

struct Summary {
    std::size_t count = 0;
    Distribution temperature;
    Distribution humidity;

    void add(const Reading& reading) {
        ++count;
        temperature.add(reading.temperature, count);
        humidity.add(reading.humidity, count);
    }

    void merge(const Summary& other) {
        temperature.merge(other.temperature, count, other.count);
        humidity.merge(other.humidity, count, other.count);
        count += other.count;
    }
};

// Every kernel uses the same partition boundaries and merge order.
template <typename Kernel>
Summary summarize_partitions(std::size_t rows, std::size_t partitions, bool parallel, Kernel kernel) {
    std::vector<Summary> partials(partitions);
    const auto chunk = rows / partitions;
    const auto remainder = rows % partitions;
    const auto process = [&](std::size_t part) {
        const auto start = part * chunk + std::min(part, remainder);
        const auto size = chunk + (part < remainder ? 1 : 0);
        partials[part] = kernel(start, size);
    };

    if (parallel && partitions > 1) {
        std::vector<std::thread> workers;
        workers.reserve(partitions - 1);
        try {
            for (std::size_t part = 1; part < partitions; ++part) {
                workers.emplace_back(process, part);
            }
        } catch (...) {
            for (auto& worker : workers) {
                worker.join();
            }
            throw;
        }
        process(0);
        for (auto& worker : workers) {
            worker.join();
        }
    } else {
        for (std::size_t part = 0; part < partitions; ++part) {
            process(part);
        }
    }

    Summary result = partials.front();
    for (std::size_t part = 1; part < partitions; ++part) {
        result.merge(partials[part]);
    }
    return result;
}

Summary summarize(const std::vector<Reading>& readings, std::size_t partitions, bool parallel) {
    return summarize_partitions(readings.size(), partitions, parallel,
        [&](std::size_t start, std::size_t size) {
            Summary result;
            for (std::size_t offset = 0; offset < size; ++offset) {
                result.add(readings[start + offset]);
            }
            return result;
        });
}

using Clock = std::chrono::steady_clock;
constexpr std::size_t trials = 5;

template <typename Run>
double measure(Run run, Summary& result) {
    const auto start = Clock::now();
    result = run();
    const auto finish = Clock::now();
    // Keep each timed calculation observable under compiler optimization.
    const auto& temperature = result.temperature;
    const auto& humidity = result.humidity;
    volatile double observed = temperature.minimum + temperature.maximum + temperature.mean
                             + temperature.squared_deviations + humidity.minimum + humidity.maximum
                             + humidity.mean + humidity.squared_deviations;
    (void)observed;
    return std::chrono::duration<double, std::milli>(finish - start).count();
}

double timed_run(const std::vector<Reading>& readings, std::size_t workers, bool parallel, Summary& result) {
    return measure([&] { return summarize(readings, workers, parallel); }, result);
}

double median(std::array<double, trials> times) {
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

void write_distribution(const Distribution& distribution, std::size_t count) {
    const double variance = std::max(0.0, distribution.squared_deviations / count);
    std::cout << ',' << distribution.minimum << ',' << distribution.maximum
              << ',' << distribution.mean << ',' << std::sqrt(variance);
}

void benchmark(const std::vector<Reading>& history, std::size_t rows, std::size_t threads) {
    std::vector<Reading> input;
    input.reserve(rows);
    for (std::size_t index = 0; index < rows; ++index) {
        input.push_back(history[index % history.size()]);
    }
    const auto workers = std::min(rows, threads);
    std::array<double, trials> serial_times;
    std::array<double, trials> parallel_times;
    Summary serial;
    Summary parallel;
    for (std::size_t trial = 0; trial < trials; ++trial) {
        if (trial % 2 == 0) {
            serial_times[trial] = timed_run(input, workers, false, serial);
            parallel_times[trial] = timed_run(input, workers, true, parallel);
        } else {
            parallel_times[trial] = timed_run(input, workers, true, parallel);
            serial_times[trial] = timed_run(input, workers, false, serial);
        }
    }

    const double serial_ms = median(serial_times);
    const double parallel_ms = median(parallel_times);
    std::cout << rows << ',' << std::min(rows, history.size()) << ','
              << (rows > history.size() ? "cycled" : "observed") << ',' << workers
              << ',' << trials << ',' << serial_ms << ',' << parallel_ms << ',';
    if (parallel_ms > 0) {
        std::cout << serial_ms / parallel_ms;
    }
    write_distribution(serial.temperature, serial.count);
    write_distribution(serial.humidity, serial.count);
    std::cout << '\n';
}

#ifdef BENCHMARK_ATLAS
// Shift the first pass by an anchor and compute the second central moment
// directly. Both kernels avoid subtracting two large sums of squares.
Distribution scalar_distribution(const double* values, std::size_t size) {
    Distribution result;
    const double anchor = values[0];
    double shifted_sum = 0;
    for (std::size_t index = 0; index < size; ++index) {
        const double value = values[index];
        result.minimum = std::min(result.minimum, value);
        result.maximum = std::max(result.maximum, value);
        shifted_sum += value - anchor;
    }
    result.mean = anchor + shifted_sum / size;
    for (std::size_t index = 0; index < size; ++index) {
        const double delta = values[index] - result.mean;
        result.squared_deviations += delta * delta;
    }
    return result;
}

Distribution neon_distribution(const double* values, std::size_t size) {
    const double anchor = values[0];
    const auto anchor_lanes = vdupq_n_f64(anchor);
    auto minimum = anchor_lanes;
    auto maximum = anchor_lanes;
    auto shifted_sums = vdupq_n_f64(0);
    const auto pairs_end = size - size % 2;

    for (std::size_t index = 0; index < pairs_end; index += 2) {
        const auto pair = vld1q_f64(values + index);
        minimum = vminq_f64(minimum, pair);
        maximum = vmaxq_f64(maximum, pair);
        shifted_sums = vaddq_f64(shifted_sums, vsubq_f64(pair, anchor_lanes));
    }
    Distribution result;
    result.minimum = vgetq_lane_f64(vpminq_f64(minimum, minimum), 0);
    result.maximum = vgetq_lane_f64(vpmaxq_f64(maximum, maximum), 0);
    double shifted_sum = vgetq_lane_f64(vpaddq_f64(shifted_sums, shifted_sums), 0);
    if (pairs_end < size) {
        const auto tail = values[pairs_end];
        result.minimum = std::min(result.minimum, tail);
        result.maximum = std::max(result.maximum, tail);
        shifted_sum += tail - anchor;
    }
    result.mean = anchor + shifted_sum / size;

    const auto means = vdupq_n_f64(result.mean);
    auto squared_deviations = vdupq_n_f64(0);
    for (std::size_t index = 0; index < pairs_end; index += 2) {
        const auto delta = vsubq_f64(vld1q_f64(values + index), means);
        squared_deviations = vaddq_f64(squared_deviations, vmulq_f64(delta, delta));
    }
    result.squared_deviations =
        vgetq_lane_f64(vpaddq_f64(squared_deviations, squared_deviations), 0);
    if (pairs_end < size) {
        const double delta = values[pairs_end] - result.mean;
        result.squared_deviations += delta * delta;
    }
    return result;
}

bool approximately_equal(double reference, double value) {
    return std::isfinite(reference) && std::isfinite(value)
        && std::abs(reference - value) <= 1e-9 * std::max(1.0, std::abs(reference));
}

bool equivalent(const Distribution& reference, const Distribution& value) {
    return reference.minimum == value.minimum && reference.maximum == value.maximum
        && approximately_equal(reference.mean, value.mean)
        && approximately_equal(reference.squared_deviations, value.squared_deviations);
}

constexpr std::size_t atlas_modes = 4;

void benchmark_atlas(const std::vector<Reading>& history, std::size_t rows, std::size_t threads) {
    std::vector<double> temperatures(rows);
    std::vector<double> humidities(rows);
    for (std::size_t index = 0; index < rows; ++index) {
        const auto& reading = history[index % history.size()];
        temperatures[index] = reading.temperature;
        humidities[index] = reading.humidity;
    }
    const auto workers = std::min(rows, threads);
    struct Mode {
        Distribution (*kernel)(const double*, std::size_t);
        bool parallel;
    };
    const std::array<Mode, atlas_modes> modes{{
        {scalar_distribution, false}, {scalar_distribution, true},
        {neon_distribution, false}, {neon_distribution, true},
    }};
    std::array<std::array<double, trials>, atlas_modes> timings;
    std::array<Summary, atlas_modes> summaries;
    for (std::size_t trial = 0; trial < trials; ++trial) {
        // Rotate the starting mode so that cache and CPU warm-up do not always favor one mode.
        for (std::size_t position = 0; position < modes.size(); ++position) {
            const auto index = (trial + position) % modes.size();
            const auto& mode = modes[index];
            timings[index][trial] = measure([&] {
                return summarize_partitions(rows, workers, mode.parallel,
                    [&](std::size_t start, std::size_t size) {
                        Summary result;
                        result.count = size;
                        result.temperature = mode.kernel(temperatures.data() + start, size);
                        result.humidity = mode.kernel(humidities.data() + start, size);
                        return result;
                    });
            }, summaries[index]);
        }
    }

    const auto& scalar = summaries.front();
    for (const auto& result : summaries) {
        if (scalar.count != result.count || !equivalent(scalar.temperature, result.temperature)
            || !equivalent(scalar.humidity, result.humidity)) {
            throw std::runtime_error("Atlas kernels disagree or input exceeds FP64 range at "
                                     + std::to_string(rows) + " rows");
        }
    }

    std::cout << rows << ',' << std::min(rows, history.size()) << ','
              << (rows > history.size() ? "cycled" : "observed") << ',' << workers << ',' << trials;
    for (const auto& times : timings) {
        std::cout << ',' << median(times);
    }
    const auto serial_neon_ms = median(timings[2]);
    std::cout << ',';
    if (serial_neon_ms > 0) {
        std::cout << median(timings[0]) / serial_neon_ms;
    }
    const auto threaded_neon_ms = median(timings[3]);
    std::cout << ',';
    if (threaded_neon_ms > 0) {
        std::cout << median(timings[1]) / threaded_neon_ms;
    }
    write_distribution(scalar.temperature, scalar.count);
    write_distribution(scalar.humidity, scalar.count);
    std::cout << '\n';
}
#endif

std::size_t positive_integer(const std::string& text, const std::string& label) {
    if (text.empty() || text.find_first_not_of("0123456789") != std::string::npos) {
        throw std::invalid_argument(label + " must be a positive integer");
    }
    const auto count = std::stoull(text);
    if (count == 0 || count > std::numeric_limits<std::size_t>::max()) {
        throw std::invalid_argument(label + " is outside the supported range");
    }
    return static_cast<std::size_t>(count);
}

void usage(std::ostream& output) {
    output << "Usage: benchmark HISTORY.csv [THREADS [ROW_COUNT ...]]\n"
              "Timings are medians over 5 runs per mode, including worker creation and joining.\n"
              "Larger requested sizes cycle through observed rows and are marked 'cycled'.\n";
#ifdef BENCHMARK_ATLAS
    output << "Atlas comparison: benchmark-atlas --atlas HISTORY.csv [THREADS [ROW_COUNT ...]]\n";
#endif
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        usage(std::cerr);
        return 2;
    }
    if (std::string(argv[1]) == "--help") {
        usage(std::cout);
        return 0;
    }
    try {
        const bool atlas = std::string(argv[1]) == "--atlas";
        const int csv_argument = atlas ? 2 : 1;
        if (argc <= csv_argument) {
            usage(std::cerr);
            return 2;
        }
#ifndef BENCHMARK_ATLAS
        if (atlas) {
            throw std::invalid_argument("--atlas requires an AArch64 benchmark-atlas build");
        }
#endif
        const auto history = read_history(argv[csv_argument]);
        const auto threads = argc > csv_argument + 1 ? positive_integer(argv[csv_argument + 1], "THREADS")
                                                     : std::max(1u, std::thread::hardware_concurrency());
        std::vector<std::size_t> sizes;
        for (int index = csv_argument + 2; index < argc; ++index) {
            sizes.push_back(positive_integer(argv[index], "ROW_COUNT"));
        }
        if (sizes.empty()) {
            sizes = {std::max<std::size_t>(1, history.size() / 100),
                     std::max<std::size_t>(1, history.size() / 10), history.size()};
            sizes.erase(std::unique(sizes.begin(), sizes.end()), sizes.end());
        }

        std::cout << "rows,source_rows_used,input_mode,workers,trials,";
#ifdef BENCHMARK_ATLAS
        if (atlas) {
            std::cout << "scalar_serial_ms,scalar_threaded_ms,neon_serial_ms,neon_threaded_ms,"
                         "serial_neon_speedup,threaded_neon_speedup,";
        } else
#endif
        {
            std::cout << "serial_ms,parallel_ms,speedup,";
        }
        std::cout << "temperature_min_c,temperature_max_c,temperature_mean_c,temperature_sd_c,"
                     "humidity_min_pct,humidity_max_pct,humidity_mean_pct,humidity_sd_pct\n"
                  << std::fixed << std::setprecision(6);
        for (const auto rows : sizes) {
#ifdef BENCHMARK_ATLAS
            if (atlas) {
                benchmark_atlas(history, rows, threads);
                continue;
            }
#endif
            benchmark(history, rows, threads);
        }
    } catch (const std::exception& error) {
        std::cerr << "benchmark: " << error.what() << '\n';
        return 1;
    }
}

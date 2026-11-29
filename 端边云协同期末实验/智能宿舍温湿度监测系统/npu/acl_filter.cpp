#include <acl/acl.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;

struct Event {
    std::string name;
    std::int64_t start;
    std::int64_t finish;
    int iteration;
};

class Timing {
public:
    template<class Operation>
    void measure(const char* name, Operation operation, int iteration = -1) {
        auto start = Clock::now();
        operation();
        auto finish = Clock::now();
        events_.push_back({name, ns(start), ns(finish), iteration});
    }

    void save(const std::string& path) const {
        std::ofstream file(path);
        file.exceptions(std::ios::badbit | std::ios::failbit);
        file << "name,tid,start_ns,end_ns,iteration\n";
        for (const auto& event : events_) {
            file << event.name << ",1," << event.start << "," << event.finish
                 << "," << event.iteration << "\n";
        }
    }

    void printSummary() const {
        std::vector<std::string> names;
        for (const auto& event : events_) {
            if (std::find(names.begin(), names.end(), event.name) == names.end()) {
                names.push_back(event.name);
            }
        }
        for (const auto& name : names) {
            std::vector<std::int64_t> samples;
            for (const auto& event : events_) {
                if (event.name == name && event.iteration >= -1) {
                    samples.push_back(event.finish - event.start);
                }
            }
            if (!samples.empty()) {
                std::sort(samples.begin(), samples.end());
                auto middle = samples.size() / 2;
                double median = samples.size() % 2
                    ? samples[middle] : (samples[middle - 1] + samples[middle]) / 2.0;
                std::cout << "median_us," << name << "," << samples.size() << ","
                          << median / 1000.0 << "\n";
            }
        }
    }

private:
    static std::int64_t ns(Clock::time_point point) {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(
            point.time_since_epoch()).count();
    }

    std::vector<Event> events_;
};

void check(aclError code, const char* action) {
    if (code != ACL_SUCCESS) {
        throw std::runtime_error(std::string(action) + " failed with ACL error " +
                                 std::to_string(code));
    }
}

std::vector<float> readTensor(const std::string& path, std::size_t size) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file || file.tellg() != static_cast<std::streamoff>(size) ||
        size % sizeof(float) != 0) {
        throw std::runtime_error("unexpected size for " + path + ", expected " +
                                 std::to_string(size) + " bytes");
    }
    std::vector<float> tensor(size / sizeof(float));
    file.seekg(0);
    if (!file.read(reinterpret_cast<char*>(tensor.data()), size)) {
        throw std::runtime_error("could not read " + path);
    }
    return tensor;
}

class Model {
public:
    void initialize() {
        check(aclInit(nullptr), "aclInit");
        initialized_ = true;
        check(aclrtSetDevice(0), "aclrtSetDevice");
        deviceSet_ = true;
        check(aclrtGetRunMode(&runMode_), "aclrtGetRunMode");
    }

    void load(const char* path) {
        check(aclmdlLoadFromFile(path, &modelId_), "aclmdlLoadFromFile");
        loaded_ = true;
        desc_ = aclmdlCreateDesc();
        if (desc_ == nullptr) {
            throw std::runtime_error("could not create model description");
        }
        check(aclmdlGetDesc(desc_, modelId_), "aclmdlGetDesc");
        if (aclmdlGetNumInputs(desc_) != 1 || aclmdlGetNumOutputs(desc_) != 1 ||
            aclmdlGetInputDataType(desc_, 0) != ACL_FLOAT ||
            aclmdlGetOutputDataType(desc_, 0) != ACL_FLOAT) {
            throw std::runtime_error("OM must have one FP32 input and output");
        }
        inputSize = aclmdlGetInputSizeByIndex(desc_, 0);
        outputSize = aclmdlGetOutputSizeByIndex(desc_, 0);
        if (inputSize == 0 || outputSize == 0) {
            throw std::runtime_error("empty model tensor");
        }
    }

    void allocate() {
        check(aclrtMalloc(&inputMemory_, inputSize, ACL_MEM_MALLOC_NORMAL_ONLY), "allocate input");
        check(aclrtMalloc(&outputMemory_, outputSize, ACL_MEM_MALLOC_NORMAL_ONLY), "allocate output");
        if (isHost()) {
            check(aclrtMallocHost(&inputHost_, inputSize), "allocate host input");
            check(aclrtMallocHost(&outputHost_, outputSize), "allocate host output");
        }
        inputDataset_ = aclmdlCreateDataset();
        outputDataset_ = aclmdlCreateDataset();
        inputBuffer_ = aclCreateDataBuffer(inputMemory_, inputSize);
        outputBuffer_ = aclCreateDataBuffer(outputMemory_, outputSize);
        if (inputDataset_ == nullptr || outputDataset_ == nullptr ||
            inputBuffer_ == nullptr || outputBuffer_ == nullptr) {
            throw std::runtime_error("could not create model dataset buffers");
        }
        check(aclmdlAddDatasetBuffer(inputDataset_, inputBuffer_), "register input buffer");
        check(aclmdlAddDatasetBuffer(outputDataset_, outputBuffer_), "register output buffer");
    }

    void prepare(const float* input) {
        if (isHost()) {
            std::memcpy(inputHost_, input, inputSize);
            check(aclrtMemcpy(inputMemory_, inputSize, inputHost_, inputSize,
                              ACL_MEMCPY_HOST_TO_DEVICE), "copy input to device");
        } else {
            // In Ascend RC, the onboard CPU can write the model's device buffer.
            std::memcpy(inputMemory_, input, inputSize);
        }
    }

    void execute() {
        check(aclmdlExecute(modelId_, inputDataset_, outputDataset_), "aclmdlExecute");
    }

    void collect(float* output) {
        if (isHost()) {
            check(aclrtMemcpy(outputHost_, outputSize, outputMemory_, outputSize,
                              ACL_MEMCPY_DEVICE_TO_HOST), "copy output to host");
            std::memcpy(output, outputHost_, outputSize);
        } else {
            std::memcpy(output, outputMemory_, outputSize);
        }
    }

    bool isHost() const { return runMode_ == ACL_HOST; }

    Model() = default;
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;

    ~Model() {
        if (inputDataset_) aclmdlDestroyDataset(inputDataset_);
        if (outputDataset_) aclmdlDestroyDataset(outputDataset_);
        if (inputBuffer_) aclDestroyDataBuffer(inputBuffer_);
        if (outputBuffer_) aclDestroyDataBuffer(outputBuffer_);
        if (inputHost_) aclrtFreeHost(inputHost_);
        if (outputHost_) aclrtFreeHost(outputHost_);
        if (inputMemory_) aclrtFree(inputMemory_);
        if (outputMemory_) aclrtFree(outputMemory_);
        if (desc_) aclmdlDestroyDesc(desc_);
        if (loaded_) aclmdlUnload(modelId_);
        if (deviceSet_) aclrtResetDevice(0);
        if (initialized_) aclFinalize();
    }

    std::size_t inputSize = 0;
    std::size_t outputSize = 0;

private:
    aclrtRunMode runMode_ = ACL_HOST;
    bool initialized_ = false;
    bool deviceSet_ = false;
    bool loaded_ = false;
    uint32_t modelId_ = 0;
    aclmdlDesc* desc_ = nullptr;
    aclmdlDataset* inputDataset_ = nullptr;
    aclmdlDataset* outputDataset_ = nullptr;
    aclDataBuffer* inputBuffer_ = nullptr;
    aclDataBuffer* outputBuffer_ = nullptr;
    void* inputMemory_ = nullptr;
    void* outputMemory_ = nullptr;
    void* inputHost_ = nullptr;
    void* outputHost_ = nullptr;
};

int run(char* argv[], int repeats, const char* outputPath) {
    Timing timing;
    Model model;
    timing.measure("ACL init", [&] { model.initialize(); });
    timing.measure("Load OM model", [&] { model.load(argv[1]); });
    timing.measure("Allocate tensor buffers", [&] { model.allocate(); });

    std::vector<float> input, reference;
    timing.measure("Read prepared input and reference", [&] {
        input = readTensor(argv[2], model.inputSize);
        reference = readTensor(argv[3], model.outputSize);
    });

    std::cout << std::fixed << std::setprecision(6) << "run_mode,"
              << (model.isHost() ? "ACL_HOST" : "ACL_DEVICE") << "\n";
    const char* inputName = model.isHost() ? "Input copy H2D" : "Input buffer fill (RC)";
    const char* outputName = model.isHost() ? "Output copy D2H" : "Output buffer read (RC)";
    std::vector<float> result(reference.size());
    const int warmups = repeats > 1 ? 3 : 0;
    for (int iteration = -warmups; iteration < repeats; ++iteration) {
        timing.measure(inputName, [&] { model.prepare(input.data()); }, iteration < 0 ? iteration - 1 : iteration);
        timing.measure(iteration < 0 ? "NPU warmup (aclmdlExecute)" : "NPU inference (aclmdlExecute)",
                       [&] { model.execute(); }, iteration < 0 ? iteration - 1 : iteration);
        timing.measure(outputName, [&] { model.collect(result.data()); }, iteration < 0 ? iteration - 1 : iteration);
    }

    double maxError = 0;
    double sumSquared = 0;
    timing.measure("Check output against CPU reference", [&] {
        for (std::size_t i = 0; i < reference.size(); ++i) {
            double error = std::abs(double(result[i]) - reference[i]);
            if (!std::isfinite(error)) {
                throw std::runtime_error("non-finite output at element " + std::to_string(i));
            }
            maxError = std::max(maxError, error);
            sumSquared += error * error;
        }
    });
    timing.save(argv[4]);
    timing.printSummary();
    std::cout << "compared_values," << result.size() << "\n"
              << "max_abs_error," << maxError << "\n"
              << "rmse," << std::sqrt(sumSquared / result.size()) << "\n";
    if (maxError > 0.005) {
        throw std::runtime_error("maximum absolute error exceeds 0.005 normalized units");
    }
    if (outputPath) {
        std::ofstream output(outputPath, std::ios::binary);
        output.exceptions(std::ios::badbit | std::ios::failbit);
        output.write(reinterpret_cast<const char*>(result.data()),
                     result.size() * sizeof(float));
    }
    return 0;
}

int main(int argc, char* argv[]) {
    if (argc != 6 && argc != 7) {
        std::cerr << "Usage: acl_filter MODEL.om INPUT.bin REFERENCE.bin TIMING.csv REPEATS [OUTPUT.bin]\n";
        return 2;
    }
    try {
        std::size_t count;
        int repeats = std::stoi(argv[5], &count);
        if (argv[5][count] != '\0' || repeats < 1 || repeats > 10000) {
            throw std::runtime_error("repeats must be an integer between 1 and 10000");
        }
        return run(argv, repeats, argc == 7 ? argv[6] : nullptr);
    } catch (const std::exception& error) {
        std::cerr << error.what() << "\n";
        return 1;
    }
}

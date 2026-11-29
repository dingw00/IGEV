#include <onnxruntime_cxx_api.h>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {
constexpr int64_t kBatch = 1;
constexpr int64_t kChannels = 3;
constexpr int64_t kHeight = 1024;
constexpr int64_t kWidth = 1280;

struct Arguments {
    fs::path model;
    fs::path left;
    fs::path right;
    fs::path output_prefix;
    bool inspect_only = false;
    bool use_cuda = false;
    int device_id = 0;
    int warmup = 0;
    int runs = 1;
};

[[noreturn]] void usage(const char* executable, const std::string& error = {}) {
    if (!error.empty()) {
        std::cerr << "Error: " << error << "\n\n";
    }
    std::cerr
        << "Usage:\n"
        << "  " << executable << " --inspect <model.onnx>\n"
        << "  " << executable
        << " <model.onnx> <left.png> <right.png> <output_prefix>"
           " [--cpu|--cuda] [--device N] [--warmup N] [--runs N]\n\n"
        << "Input images must be rectified RGB/BGR images of exactly 1280x1024.\n"
        << "The program writes <output_prefix>.bin, _u16.png and _color.png.\n";
    throw std::invalid_argument("invalid command line");
}

int parse_non_negative(const char* text, const std::string& name) {
    try {
        const int value = std::stoi(text);
        if (value < 0) throw std::out_of_range("negative");
        return value;
    } catch (...) {
        throw std::invalid_argument(name + " must be a non-negative integer");
    }
}

Arguments parse_arguments(int argc, char** argv) {
    if (argc == 3 && std::string(argv[1]) == "--inspect") {
        Arguments args;
        args.model = fs::u8path(argv[2]);
        args.inspect_only = true;
        return args;
    }
    if (argc < 5) usage(argv[0]);

    Arguments args;
    args.model = fs::u8path(argv[1]);
    args.left = fs::u8path(argv[2]);
    args.right = fs::u8path(argv[3]);
    args.output_prefix = fs::u8path(argv[4]);

    for (int i = 5; i < argc; ++i) {
        const std::string option = argv[i];
        if (option == "--cpu") {
            args.use_cuda = false;
        } else if (option == "--cuda") {
            args.use_cuda = true;
        } else if (option == "--device" && i + 1 < argc) {
            args.device_id = parse_non_negative(argv[++i], "--device");
        } else if (option == "--warmup" && i + 1 < argc) {
            args.warmup = parse_non_negative(argv[++i], "--warmup");
        } else if (option == "--runs" && i + 1 < argc) {
            args.runs = parse_non_negative(argv[++i], "--runs");
            if (args.runs == 0) throw std::invalid_argument("--runs must be at least 1");
        } else {
            usage(argv[0], "unknown or incomplete option: " + option);
        }
    }
    return args;
}

cv::Mat read_image(const fs::path& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) throw std::runtime_error("cannot open image: " + path.u8string());
    const std::vector<unsigned char> bytes(
        (std::istreambuf_iterator<char>(stream)), std::istreambuf_iterator<char>());
    cv::Mat image = cv::imdecode(bytes, cv::IMREAD_COLOR);
    if (image.empty()) throw std::runtime_error("cannot decode image: " + path.u8string());
    return image;
}

void write_image(const fs::path& path, const cv::Mat& image) {
    std::vector<unsigned char> encoded;
    const std::string extension = path.extension().u8string();
    if (!cv::imencode(extension, image, encoded)) {
        throw std::runtime_error("cannot encode image: " + path.u8string());
    }
    std::ofstream stream(path, std::ios::binary);
    if (!stream) throw std::runtime_error("cannot create image: " + path.u8string());
    stream.write(reinterpret_cast<const char*>(encoded.data()),
                 static_cast<std::streamsize>(encoded.size()));
}

std::vector<float> image_to_nchw_rgb(const fs::path& path) {
    const cv::Mat bgr = read_image(path);
    if (bgr.cols != kWidth || bgr.rows != kHeight) {
        throw std::runtime_error(
            "expected 1280x1024 image, got " + std::to_string(bgr.cols) + "x" +
            std::to_string(bgr.rows) + ": " + path.u8string());
    }

    cv::Mat rgb;
    cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);
    const size_t plane = static_cast<size_t>(kHeight * kWidth);
    std::vector<float> tensor(static_cast<size_t>(kChannels) * plane);
    for (int y = 0; y < rgb.rows; ++y) {
        const auto* row = rgb.ptr<cv::Vec3b>(y);
        for (int x = 0; x < rgb.cols; ++x) {
            const size_t index = static_cast<size_t>(y) * kWidth + x;
            tensor[index] = static_cast<float>(row[x][0]);
            tensor[plane + index] = static_cast<float>(row[x][1]);
            tensor[2 * plane + index] = static_cast<float>(row[x][2]);
        }
    }
    return tensor;
}

std::string shape_string(const std::vector<int64_t>& shape) {
    std::string result = "[";
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i) result += ",";
        result += std::to_string(shape[i]);
    }
    return result + "]";
}

void inspect_session(Ort::Session& session) {
    Ort::AllocatorWithDefaultOptions allocator;
    std::cout << "Inputs:\n";
    for (size_t i = 0; i < session.GetInputCount(); ++i) {
        auto name = session.GetInputNameAllocated(i, allocator);
        auto info = session.GetInputTypeInfo(i).GetTensorTypeAndShapeInfo();
        std::cout << "  " << name.get() << " " << shape_string(info.GetShape()) << "\n";
    }
    std::cout << "Outputs:\n";
    for (size_t i = 0; i < session.GetOutputCount(); ++i) {
        auto name = session.GetOutputNameAllocated(i, allocator);
        auto info = session.GetOutputTypeInfo(i).GetTensorTypeAndShapeInfo();
        std::cout << "  " << name.get() << " " << shape_string(info.GetShape()) << "\n";
    }
}

void check_contract(Ort::Session& session) {
    if (session.GetInputCount() != 2 || session.GetOutputCount() != 1) {
        throw std::runtime_error("model must have two inputs and one output");
    }
    const std::vector<int64_t> expected_input{kBatch, kChannels, kHeight, kWidth};
    for (size_t i = 0; i < 2; ++i) {
        const auto info = session.GetInputTypeInfo(i).GetTensorTypeAndShapeInfo();
        const auto actual_shape = info.GetShape();
        const bool compatible_shape = actual_shape.size() == expected_input.size() &&
            std::equal(actual_shape.begin(), actual_shape.end(), expected_input.begin(),
                [](int64_t actual, int64_t expected) {
                    return actual == -1 || actual == expected;
                });
        if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
            !compatible_shape) {
            throw std::runtime_error("unexpected input contract at index " + std::to_string(i));
        }
    }
}

void save_disparity(const fs::path& prefix, const float* data) {
    if (!prefix.parent_path().empty()) fs::create_directories(prefix.parent_path());
    const size_t count = static_cast<size_t>(kHeight * kWidth);

    fs::path raw_path = prefix;
    raw_path += ".bin";
    std::ofstream raw(raw_path, std::ios::binary);
    if (!raw) throw std::runtime_error("cannot create output: " + raw_path.u8string());
    raw.write(reinterpret_cast<const char*>(data),
              static_cast<std::streamsize>(count * sizeof(float)));

    cv::Mat disparity(static_cast<int>(kHeight), static_cast<int>(kWidth), CV_32FC1,
                      const_cast<float*>(data));
    cv::Mat clean = disparity.clone();
    cv::patchNaNs(clean, 0.0);
    cv::max(clean, 0.0, clean);

    cv::Mat disparity_u16;
    clean.convertTo(disparity_u16, CV_16UC1, 256.0);
    fs::path u16_path = prefix;
    u16_path += "_u16.png";
    write_image(u16_path, disparity_u16);

    double min_value = 0.0;
    double max_value = 0.0;
    cv::minMaxLoc(clean, &min_value, &max_value);
    cv::Mat normalized;
    const double scale = max_value > min_value ? 255.0 / (max_value - min_value) : 1.0;
    clean.convertTo(normalized, CV_8UC1, scale, -min_value * scale);
    cv::Mat color;
    cv::applyColorMap(normalized, color, cv::COLORMAP_JET);
    fs::path color_path = prefix;
    color_path += "_color.png";
    write_image(color_path, color);

    std::cout << std::fixed << std::setprecision(3)
              << "Disparity range: [" << min_value << ", " << max_value << "] px\n"
              << "Saved: " << raw_path.u8string() << "\n"
              << "       " << u16_path.u8string() << " (value = disparity * 256)\n"
              << "       " << color_path.u8string() << "\n";
}
}  // namespace

int main(int argc, char** argv) {
    try {
        const Arguments args = parse_arguments(argc, argv);
        if (!fs::is_regular_file(args.model)) {
            throw std::runtime_error("model does not exist: " + args.model.u8string());
        }

        Ort::Env environment(ORT_LOGGING_LEVEL_WARNING, "ggev_onnx");
        Ort::SessionOptions options;
        options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        options.SetIntraOpNumThreads(1);
        if (args.use_cuda) {
            OrtCUDAProviderOptions cuda_options{};
            cuda_options.device_id = args.device_id;
            cuda_options.arena_extend_strategy = 0;
            cuda_options.cudnn_conv_algo_search = OrtCudnnConvAlgoSearchDefault;
            cuda_options.do_copy_in_default_stream = 1;
            options.AppendExecutionProvider_CUDA(cuda_options);
            std::cout << "Execution provider: CUDA device " << args.device_id << "\n";
        } else {
            std::cout << "Execution provider: CPU\n";
        }

        Ort::Session session(environment, args.model.c_str(), options);
        inspect_session(session);
        check_contract(session);
        if (args.inspect_only) {
            std::cout << "Model contract is valid.\n";
            return 0;
        }

        std::vector<float> left = image_to_nchw_rgb(args.left);
        std::vector<float> right = image_to_nchw_rgb(args.right);
        const std::array<int64_t, 4> input_shape{kBatch, kChannels, kHeight, kWidth};
        Ort::MemoryInfo memory =
            Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        Ort::Value left_tensor = Ort::Value::CreateTensor<float>(
            memory, left.data(), left.size(), input_shape.data(), input_shape.size());
        Ort::Value right_tensor = Ort::Value::CreateTensor<float>(
            memory, right.data(), right.size(), input_shape.data(), input_shape.size());
        std::array<Ort::Value, 2> input_tensors{std::move(left_tensor), std::move(right_tensor)};
        const std::array<const char*, 2> input_names{"leftImage", "rightImage"};
        const std::array<const char*, 1> output_names{"disparity"};

        auto run_once = [&]() {
            return session.Run(Ort::RunOptions{nullptr}, input_names.data(), input_tensors.data(),
                               input_tensors.size(), output_names.data(), output_names.size());
        };
        for (int i = 0; i < args.warmup; ++i) run_once();

        std::vector<Ort::Value> outputs;
        const auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < args.runs; ++i) outputs = run_once();
        const auto stop = std::chrono::steady_clock::now();
        const double elapsed_ms =
            std::chrono::duration<double, std::milli>(stop - start).count() / args.runs;

        const auto output_info = outputs.at(0).GetTensorTypeAndShapeInfo();
        if (output_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
            output_info.GetElementCount() != static_cast<size_t>(kHeight * kWidth)) {
            throw std::runtime_error("unexpected disparity output");
        }
        std::cout << std::fixed << std::setprecision(2)
                  << "Average inference time: " << elapsed_ms << " ms (" << args.runs
                  << " run(s))\n";
        save_disparity(args.output_prefix, outputs[0].GetTensorData<float>());
        return 0;
    } catch (const Ort::Exception& error) {
        std::cerr << "ONNX Runtime error: " << error.what() << "\n";
        return 2;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << "\n";
        return 1;
    }
}

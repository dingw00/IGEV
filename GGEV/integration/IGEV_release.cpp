#include "../include/stereo.h"
#include "C:\\Users\\bandari\\Desktop\\teaPluckingV3.1\\utils\\utils.h"
#include <iostream>
#include <vector>
#include <opencv2/opencv.hpp>
#include <onnxruntime_cxx_api.h>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <iomanip>
#include <mutex>
#include <string>
#include <thread>

namespace
{
using ProfileClock = std::chrono::steady_clock;
// Diagnostics are intentionally disabled for continuous/video inference.
// Profiling records every node and GPU monitoring spawns nvidia-smi processes;
// both can induce substantial overhead and unstable latency on a 4 GB GPU.
constexpr bool kEnableOrtNodeProfile = false;
constexpr bool kEnableGpuMonitor = false;
constexpr auto kGpuSampleInterval = std::chrono::milliseconds(500);

double elapsedMs(const ProfileClock::time_point& begin, const ProfileClock::time_point& end)
{
	return std::chrono::duration<double, std::milli>(end - begin).count();
}

std::string queryGpuStatus()
{
	const char* command =
		"nvidia-smi --query-gpu=timestamp,temperature.gpu,pstate,"
		"clocks.current.graphics,clocks.current.memory,utilization.gpu,"
		"memory.used,power.draw --format=csv,noheader,nounits 2>NUL";
	FILE* pipe = _popen(command, "r");
	if (pipe == nullptr) return "nvidia-smi unavailable";
	char buffer[1024]{};
	std::string result;
	while (std::fgets(buffer, static_cast<int>(sizeof(buffer)), pipe) != nullptr) result += buffer;
	_pclose(pipe);
	while (!result.empty() && (result.back() == '\n' || result.back() == '\r')) result.pop_back();
	return result.empty() ? "nvidia-smi returned no data" : result;
}

class GpuMonitor
{
public:
	void start()
	{
		if (!kEnableGpuMonitor) return;
		stopRequested_ = false;
		addSample("before", queryGpuStatus());
		worker_ = std::thread([this]()
		{
			std::unique_lock<std::mutex> lock(waitMutex_);
			while (!waitCv_.wait_for(lock, kGpuSampleInterval,
				[this]() { return stopRequested_.load(); }))
			{
				lock.unlock();
				addSample("during", queryGpuStatus());
				lock.lock();
			}
		});
	}

	void stopAndPrint()
	{
		if (!kEnableGpuMonitor) return;
		stopRequested_ = true;
		waitCv_.notify_all();
		if (worker_.joinable()) worker_.join();
		addSample("after", queryGpuStatus());
		std::lock_guard<std::mutex> lock(samplesMutex_);
		std::cout << "[GPU PROFILE] timestamp, temp(C), pstate, graphics(MHz), "
			"memory(MHz), utilization(%), memory(MiB), power(W)" << std::endl;
		for (const auto& sample : samples_) std::cout << "[GPU PROFILE] " << sample << std::endl;
	}

private:
	void addSample(const char* phase, const std::string& value)
	{
		std::lock_guard<std::mutex> lock(samplesMutex_);
		samples_.emplace_back(std::string(phase) + ": " + value);
	}

	std::atomic<bool> stopRequested_{ false };
	std::condition_variable waitCv_;
	std::mutex waitMutex_;
	std::mutex samplesMutex_;
	std::thread worker_;
	std::vector<std::string> samples_;
};
} // namespace

class stereo::IGEV::IGEVImpl
{
public:
	IGEVImpl();
	~IGEVImpl();
public:
	/**
	 * @brief 图像尺寸扩充.
	 * @param [in/out] leftImage  极线校正后的左图
	 * @param [in/out] rightImage 极线校正后的右图
	 */
	void padding(cv::Mat& leftImage, cv::Mat& rightImage);
	/**
	 * @brief 图像尺寸复原.
	 * @param [in/out] disparity 视差图
	 */
	void unpadding(cv::Mat& disparity);
public:

	Ort::Env m_ortEnv = Ort::Env(OrtLoggingLevel::ORT_LOGGING_LEVEL_ERROR, "IGEV-Stereo");
	Ort::Session* m_ortSession = nullptr;
	std::vector<int> m_pad;
	bool m_profileActive = false;
	size_t m_runCount = 0;
};

stereo::IGEV::IGEV()
{
	this->impl = std::make_unique<IGEVImpl>();
}

stereo::IGEV::~IGEV()
{
}

void stereo::IGEV::loadONNXModel(const std::string& modelPath)
{
	OrtCUDAProviderOptions cudaOption{};  // zero-init to avoid undefined behavior
	cudaOption.cudnn_conv_algo_search = OrtCudnnConvAlgoSearchDefault;
	cudaOption.device_id = 0;
	// Keep CUDA allocations in a reusable power-of-two arena. The previous
	// kSameAsRequested strategy repeatedly grows/reshapes allocations and is
	// unstable for this ~3.9 GB GGEV graph on a 4 GB GTX 1650.
	cudaOption.arena_extend_strategy = 0;
	cudaOption.gpu_mem_limit = SIZE_MAX;
	cudaOption.do_copy_in_default_stream = 1;
	Ort::SessionOptions ortSessionOptions;
	try
	{
		ortSessionOptions.SetGraphOptimizationLevel(ORT_ENABLE_ALL);
		ortSessionOptions.SetExecutionMode(ORT_SEQUENTIAL);
		ortSessionOptions.SetIntraOpNumThreads(1);
		if (kEnableOrtNodeProfile)
		{
			ortSessionOptions.EnableProfiling(L"ggev_ort_profile");
			this->impl->m_profileActive = true;
		}
		ortSessionOptions.AppendExecutionProvider_CUDA(cudaOption);
		std::cout << "[ORT PROFILE] CUDAExecutionProvider configured: device=0, "
			"cudnn_algo=DEFAULT, graph_optimization=ALL" << std::endl;
	}
	catch (const Ort::Exception& e)
	{
		std::string errstr = std::string(e.what());
		LOG("ERROR", "CUDA provider unavailable: %s", errstr.c_str());
		throw std::runtime_error("CUDA provider unavailable; CPU fallback is disabled: " + errstr);
	}
	std::wstring widestr = std::wstring(modelPath.begin(), modelPath.end());
	try
	{
		LOG("INFO", "%s", "Loading IGEV ONNX model...");
		this->impl->m_ortSession = new Ort::Session(this->impl->m_ortEnv, widestr.c_str(), ortSessionOptions);
		LOG("INFO", "%s", "IGEV ONNX model loaded.");
	}
	catch (const Ort::Exception& e)
	{
		std::string errstr = std::string(e.what());
		LOG("ERROR", "%s", errstr.c_str());
		throw std::runtime_error(errstr);
	}
}

void stereo::IGEV::compute(const cv::Mat& leftImage, const cv::Mat& rightImage, cv::Mat& disparity)
{
	const auto totalStart = ProfileClock::now();
	if (leftImage.empty() || rightImage.empty() || leftImage.size() != rightImage.size()
		|| leftImage.type() != CV_8UC3 || rightImage.type() != CV_8UC3)
	{
		std::string errstr = "Invalid input images.";
		LOG("ERROR", "%s", errstr.c_str());
		throw std::runtime_error(errstr);
	}

	cv::Mat left = leftImage.clone();
	cv::Mat right = rightImage.clone();
	cv::Mat disp = cv::Mat::zeros(left.size(), CV_32FC1);
	this->impl->padding(left, right);
	const auto prepareEnd = ProfileClock::now();
	//Mat[H, W, C] -> Tensor[B, C, H, W]
	cv::Mat leftBlob = cv::dnn::blobFromImage(left, 1.0, left.size(), cv::Scalar(0, 0, 0), true, false);
	cv::Mat rightBlob = cv::dnn::blobFromImage(right, 1.0, right.size(), cv::Scalar(0, 0, 0), true, false);
	const auto blobEnd = ProfileClock::now();
	std::vector<int64_t> inputTensorShape = { 1, 3, left.rows, left.cols };
	size_t inputTensorSize = 3 * left.rows * left.cols;
	Ort::MemoryInfo ortMemoryInfo = Ort::MemoryInfo::CreateCpu(OrtAllocatorType::OrtDeviceAllocator, OrtMemType::OrtMemTypeDefault);
	Ort::Value leftTensor = Ort::Value::CreateTensor<float>(ortMemoryInfo, (float*)leftBlob.data, inputTensorSize, inputTensorShape.data(), inputTensorShape.size());
	Ort::Value rightTensor = Ort::Value::CreateTensor<float>(ortMemoryInfo, (float*)rightBlob.data, inputTensorSize, inputTensorShape.data(), inputTensorShape.size());
	std::vector<Ort::Value> ortInputs;
	ortInputs.push_back(std::move(leftTensor));
	ortInputs.push_back(std::move(rightTensor));
	std::vector<const char*> input_node_names = { "leftImage","rightImage" };
	std::vector<const char*> output_node_names = { "disparity" };
	const auto tensorEnd = ProfileClock::now();
	GpuMonitor gpuMonitor;
	gpuMonitor.start();
	const auto runStart = ProfileClock::now();
	std::vector<Ort::Value> dispTensors =
		this->impl->m_ortSession->Run(
			Ort::RunOptions{ nullptr },
			input_node_names.data(),
			ortInputs.data(),
			2,
			output_node_names.data(),
			1);
	const auto runEnd = ProfileClock::now();
	gpuMonitor.stopAndPrint();
	float* floatarr = dispTensors[0].GetTensorMutableData<float>();
	disp = cv::Mat(left.size(), CV_32FC1, floatarr);
	this->impl->unpadding(disp);
	disparity = disp.clone();
	const auto totalEnd = ProfileClock::now();
	++this->impl->m_runCount;
	std::cout << std::fixed << std::setprecision(3)
		<< "[IGEV PROFILE] run=" << this->impl->m_runCount
		<< " prepare=" << elapsedMs(totalStart, prepareEnd) << " ms"
		<< " blobFromImage=" << elapsedMs(prepareEnd, blobEnd) << " ms"
		<< " tensorSetup=" << elapsedMs(blobEnd, tensorEnd) << " ms"
		<< " pureSessionRun=" << elapsedMs(runStart, runEnd) << " ms"
		<< " postprocess=" << elapsedMs(runEnd, totalEnd) << " ms"
		<< " totalIncludingMonitor=" << elapsedMs(totalStart, totalEnd) << " ms"
		<< std::endl;
}

void stereo::IGEV::compute(const std::vector<cv::Mat>& leftImages, const std::vector<cv::Mat>& rightImages, std::vector<cv::Mat>& disparities)
{
	if (leftImages.size() != rightImages.size())
	{
		std::string errstr = "Input images must be the same size.";
		LOG("ERROR", "%s", errstr.c_str());
		throw std::runtime_error(errstr);
	}

	// Padding
	std::vector<cv::Mat> leftPad, rightPad;
	for (int i = 0; i < leftImages.size(); ++i)
	{
		cv::Mat left = leftImages[i].clone();
		cv::Mat right = rightImages[i].clone();
		this->impl->padding(left, right);
		leftPad.push_back(left.clone());
		rightPad.push_back(right.clone());
	}

	// Mat[B, H, W, C] -> Tensor[B, C, H, W]
	cv::Mat leftBlob = cv::dnn::blobFromImages(leftPad, 1.0, leftPad[0].size(), cv::Scalar(0, 0, 0), true, false);
	cv::Mat rightBlob = cv::dnn::blobFromImages(rightPad, 1.0, rightPad[0].size(), cv::Scalar(0, 0, 0), true, false);
	int numImages = leftPad.size();
	int channels = 3;
	int imageRows = leftPad[0].rows;
	int imageCols = rightPad[0].cols;
	std::vector<int64_t> inputTensorShape = { numImages, channels, imageRows, imageCols };
	size_t inputTensorSize = numImages * channels * imageRows * imageCols;
	Ort::MemoryInfo ortMemoryInfo = Ort::MemoryInfo::CreateCpu(OrtAllocatorType::OrtDeviceAllocator, OrtMemType::OrtMemTypeDefault);
	Ort::Value leftTensor = Ort::Value::CreateTensor<float>(ortMemoryInfo, (float*)leftBlob.data, inputTensorSize, inputTensorShape.data(), inputTensorShape.size());
	Ort::Value rightTensor = Ort::Value::CreateTensor<float>(ortMemoryInfo, (float*)rightBlob.data, inputTensorSize, inputTensorShape.data(), inputTensorShape.size());

	std::vector<Ort::Value> ortInputs;
	ortInputs.push_back(std::move(leftTensor));
	ortInputs.push_back(std::move(rightTensor));
	std::vector<const char*> input_node_names = { "leftImage","rightImage" };
	std::vector<const char*> output_node_names = { "disparity" };

	std::vector<Ort::Value> dispTensors =
		this->impl->m_ortSession->Run(
			Ort::RunOptions{ nullptr },
			input_node_names.data(),
			ortInputs.data(),
			2,
			output_node_names.data(),
			1);

	// Tensor[B, C, H, W] -> Mat[B, H, W, C] & unpadding
	float* floatarr = dispTensors[0].GetTensorMutableData<float>();
	int mat_size = imageRows * imageCols;
	for (int i = 0; i < numImages; ++i)
	{
		float* mat_data = floatarr + i * mat_size;
		cv::Mat disp(leftPad[i].size(), CV_32FC1, mat_data);
		this->impl->unpadding(disp);
		disparities.push_back(disp.clone());
	}
}

stereo::IGEV::IGEVImpl::IGEVImpl()
{
}

stereo::IGEV::IGEVImpl::~IGEVImpl()
{
	if (this->m_ortSession != nullptr)
	{
		if (this->m_profileActive)
		{
			try
			{
				Ort::AllocatorWithDefaultOptions allocator;
				auto profilePath = this->m_ortSession->EndProfilingAllocated(allocator);
				std::cout << "[ORT PROFILE] node profile saved to: "
					<< profilePath.get() << std::endl;
			}
			catch (const Ort::Exception& e)
			{
				std::cerr << "[ORT PROFILE] failed to finalize profile: "
					<< e.what() << std::endl;
			}
		}
		delete this->m_ortSession;
	}
}

void stereo::IGEV::IGEVImpl::padding(cv::Mat& leftImage, cv::Mat& rightImage)
{
	int divis_by = 32;
	int height = leftImage.rows;
	int width = rightImage.cols;
	int pad_ht = (((height / divis_by) + 1) * divis_by - height) % divis_by;
	int pad_wd = (((width / divis_by) + 1) * divis_by - width) % divis_by;
	this->m_pad = { pad_wd / 2, pad_wd - pad_wd / 2,pad_ht / 2, pad_ht - pad_ht / 2 };
	cv::copyMakeBorder(leftImage, leftImage, this->m_pad[2], this->m_pad[3], this->m_pad[0], this->m_pad[1], cv::BORDER_REPLICATE);
	cv::copyMakeBorder(rightImage, rightImage, this->m_pad[2], this->m_pad[3], this->m_pad[0], this->m_pad[1], cv::BORDER_REPLICATE);
}

void stereo::IGEV::IGEVImpl::unpadding(cv::Mat& disparity)
{
	int height = disparity.rows;
	int width = disparity.cols;
	std::vector<int> unpad = { this->m_pad[2], height - this->m_pad[3], this->m_pad[0], width - this->m_pad[1] };
	disparity = disparity(cv::Rect(unpad[2], unpad[0], unpad[3] - unpad[2], unpad[1] - unpad[0]));
}

/****  Copyright (c) 2026-2026 HongYun Tech. All rights reserved.  ****
 * \文件名    StereoMatcher.cpp
 * \功能描述  双目匹配器实现，对双目相机输出的图像进行预处理，生成视差图和点云
 *
 * \创建者    dingw
 * \日期      Nov 2025
 *
 * \修改日志
 * 20261026  dingw  补齐TensorRT runtime、执行上下文、显存查询及主机缓冲区分配失败检查，
 *                  加载失败统一清理资源并阻止未加载推理；引擎文件缓冲区改为自动释放。（gen by GPT）
 * 20260921  dingw  ONNX CUDA EP创建前用Ort::GetAvailableProviders()校验CUDAExecutionProvider是否可用，
 *                  避免纯CPU版ORT下直接调用AppendExecutionProvider_CUDA导致崩溃 (gen by claude)
 * 20260919  dingw  完善deserializeCudaEngine()的文件读取健壮性：文件大小改用size_t/std::streamoff，避免大文件
 *                  (>2GB)时溢出 (gen by claude)
 *  20260918   zqe    增加线程CPU亲和设置
 * 20260528   dingw  Deleted member variables including modelPath, modelLoaded, and 
 *			         modelChoicesONNX/modelChoicesTRT (moved to SharedData). Adjusted
 *					 the contructor and the way to access these atomic variables from 
 *				     SharedData accordingly.
 * 30Apr2026  hj     Added TT 9+ support to IGEVStereoMatcherTRT::get_element_size()..
 * 08Aug2025  dingw  Initial creation.
 *********************************************************************/
#include "StereoMatcher.h"
#include <memory>
#include "AppLog.h"
#include "CpuAffinity.h"


#ifdef __linux__
#include <pthread.h>
#include <sched.h>
#endif

IGEVStereoMatcher::IGEVStereoMatcher(SharedData* sharedData) : sharedData(sharedData) { 
	
}

IGEVStereoMatcher::~IGEVStereoMatcher() {}


std::pair<cv::Mat, cv::Mat> IGEVStereoMatcher::preprocess(const cv::Mat& leftImage, const cv::Mat& rightImage)
{
	if (leftImage.empty() || rightImage.empty() || leftImage.size() != rightImage.size()
		|| leftImage.type() != CV_8UC3 || rightImage.type() != CV_8UC3)
	{
		std::string errstr = "Invalid input images.";
		throw std::runtime_error(errstr);
	}
	// 输入图像预处理
	cv::Mat _leftImage = leftImage.clone();
	cv::Mat _rightImage = rightImage.clone();
	padding(_leftImage, _rightImage);

	return { _leftImage, _rightImage };
}

void IGEVStereoMatcher::postprocess(cv::Mat& disparity) {
	unpadding(disparity);
}


/***********************************************************************/
/*                           辅助函数                                   */
/***********************************************************************/
void IGEVStereoMatcher::padding(cv::Mat& leftImage, cv::Mat& rightImage)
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

void IGEVStereoMatcher::unpadding(cv::Mat& disparity)
{
	int height = disparity.rows;
	int width = disparity.cols;
	std::vector<int> unpad = { this->m_pad[2], height - this->m_pad[3], this->m_pad[0], width - this->m_pad[1] };
	disparity = disparity(cv::Rect(unpad[2], unpad[0], unpad[3] - unpad[2], unpad[1] - unpad[0]));
}


/***********************************************************************/
/*                      IGEVStereoMatcher的实现类                       */
/***********************************************************************/
#ifdef USE_TENSORRT
/* 使用TENSORRT加载和运行双目匹配模型的实现类 */

IGEVStereoMatcherTRT::~IGEVStereoMatcherTRT()
{
	unloadModel();
}

void IGEVStereoMatcherTRT::deserializeCudaEngine(std::string modelPath) {
	if (!runTime) {
		AppendLog("Cannot deserialize stereo engine: TensorRT runtime is unavailable", "ERROR");
		return;
	}
	std::ifstream file(modelPath, std::ios::binary);			// 以二进制方式打开
	char* trtModelStream = NULL;							// 定义一个字符指针，用于读取engine文件数据
	size_t size = 0;										// 存储二进制文件字符的数量（改为size_t，避免大文件(>2GB)时int溢出）
	if (!file.good()) {
		qDebug() << "Failed to open TensorRT engine file: " << QString::fromStdString(modelPath);
		return;
	}
	file.seekg(0, file.end);							//将文件指针移动到文件末尾
	std::streamoff fileSize = file.tellg();			//获取当前文件指针的位置，即文件的大小（64位，避免溢出）
	file.seekg(0, file.beg);							//文件指针移回文件开始处
	if (fileSize <= 0) {
		qDebug() << "Invalid TensorRT engine file size for: " << QString::fromStdString(modelPath);
		return;
	}
	size = static_cast<size_t>(fileSize);
	qDebug() << "TensorRT engine file size: " << (size / 1024.0 / 1024.0) << "MB";
	trtModelStream = new char[size];					//分配足够的内存储存文件内容
	std::unique_ptr<char[]> model_buffer(trtModelStream);
	file.read(trtModelStream, size);					//读取文件信息，并存储在trtModelStream
	if (!file) {
		qDebug() << "Failed to fully read TensorRT engine file (read " << file.gcount() << " of " << size << " bytes).";
		return;
	}
	//file.close();										//关闭文件

	this->engine = this->runTime->deserializeCudaEngine(trtModelStream, size);

}

bool IGEVStereoMatcherTRT::loadModel(std::string modelPath, bool useGPU) {

	std::lock_guard<std::mutex> lock(m_mutex);  // 加锁保护模型加载过程，防止多线程同时加载模型导致资源冲突
	
    // 设置CPU亲和性为普通线程模式（0 到 n-2 核心），避免干扰实时线程（n-1 核心）
    setCpuAffinityForCurrentThread();

	if (sharedData->camStatus.stereoMatcherStatus->stereoModelLoaded) {
		if ((modelPath == sharedData->getStereoModelPath()) && 
			(useGPU == sharedData->camStatus.stereoMatcherStatus->useGPU)) {
			qDebug() << "IGEV TRT Model already loaded.";
			return true;  // 已加载相同模型，无需重新加载
		}
		qDebug() << "Unloading current TRT model before loading new one.";
	}
	unloadModel();

	QMap<DLEngine, std::vector<QString>> modelChoices = sharedData->getStereoModelChoices();
	std::vector<QString> modelChoicesTRT = modelChoices.contains(DLEngine::TRT) ? 
		modelChoices[DLEngine::TRT] : std::vector<QString>();
	if (std::find(modelChoicesTRT.begin(), modelChoicesTRT.end(), modelPath) == modelChoicesTRT.end())
	{
		qDebug() << "Model file not found in available model files.";
		return false;
	}
	
	qDebug() << "<< Loading Stereo Match FFLO TensorRT model: " << QString::fromStdString(modelPath);
	qDebug() << "Inference Device (Stereo Match FFLO): GPU";
	
	// ========== 关键修复：设置CPU亲和性,避免TensorRT线程干扰CPU15 ==========
	setCpuAffinityForCurrentThread();
	// ========================================================================
	
	try {
		Timer timer(readConfig("projDir").toStdString() + "output/cam_timer.log");
		timer.start("Load Stereo Matcher FFLO Model - TensorRT - " + std::string(useGPU ? "GPU" : "CPU") + " - " +
			std::filesystem::path(modelPath).filename().string());
		// 创建运行时
		this->runTime = nvinfer1::createInferRuntime(this->logger);
		if (!this->runTime) {
			AppendLog("Cannot create stereo TensorRT runtime; model loading aborted", "ERROR");
			sharedData->camStatus.stereoMatcherStatus->stereoModelLoaded = false;
			return false;
		}
		qDebug() << "TensorRT Runtime created successfully.";
		// 反序列化引擎
		deserializeCudaEngine(modelPath);

		if (!this->engine) { // 如果反序列化失败，尝试加载适配当前GPU的模型
			qDebug() << "Failed to deserialize TensorRT engine. Attempting to load model adapted for current GPU.";
			std::filesystem::path p(modelPath);
			modelPath = p.parent_path().string() + "/" + p.stem().string() + "_RTX5060" + p.extension().string();
			deserializeCudaEngine(modelPath);
			if (!this->engine) {
				unloadModel();
				qDebug() << "Failed to load TensorRT engine for current GPU. Please check the model file.";
				return false;
			}
		}
		qDebug() << "TensorRT Engine loaded successfully for current GPU.";
		// 检查GPU内存状态
		size_t free_memory = 0;
		size_t total_memory = 0;
		const cudaError_t memory_status = cudaMemGetInfo(&free_memory, &total_memory);
		if (memory_status != cudaSuccess) {
			AppendLog("Cannot query stereo GPU memory: " + QString(cudaGetErrorString(memory_status)), "ERROR");
			unloadModel();
			return false;
		}
		qDebug() << "GPU Memory - Free: " << free_memory / 1024 / 1024 << "MB, Total: " << total_memory / 1024 / 1024 << "MB";
		this->logger.log(nvinfer1::ILogger::Severity::kINFO,
			("GPU Memory - Free: " + std::to_string(free_memory / 1024 / 1024) +
				"MB, Total: " + std::to_string(total_memory / 1024 / 1024) + "MB").c_str());
		if (free_memory < 100 * 1024 * 1024) { // 少于100MB
			this->logger.log(nvinfer1::ILogger::Severity::kWARNING, "Low GPU memory available");
			unloadModel();
			return false;
		}
		this->context = this->engine->createExecutionContext();
		if (!this->context) {
			AppendLog("Cannot create stereo TensorRT execution context", "ERROR");
			unloadModel();
			return false;
		}

		// 遍历所有绑定，收集信息
		for (int i = 0; i < this->engine->getNbIOTensors(); i++) { // engine->getNbBindings()
			// 判断是输入还是输出
			const char* tensor_name = this->engine->getIOTensorName(i);
			if (this->engine->getTensorIOMode(tensor_name) == nvinfer1::TensorIOMode::kINPUT) {
				inputIndices.push_back(i);
				numInputs++;
			}
			else {
				outputIndices.push_back(i);
				numOutputs++;
			}
			// 获取绑定维度
			nvinfer1::Dims dims = engine->getTensorShape(tensor_name);
			bindingDims.push_back(dims);
			// 获取数据类型
			nvinfer1::DataType type = engine->getTensorDataType(tensor_name);
			bindingTypes.push_back(type);
			// 计算缓冲区大小
			size_t size = calculate_buffer_size(dims, type);
			bufferSizes.push_back(size);
		}
		std::cout << "TRT allocated buffers successfully: " << numInputs << " Inputs, " << 
			numOutputs << " Outputs." << std::endl;
		//this->allocateDeviceBuffers();
		this->allocateHostBuffers();
		timer.stop();
	} catch (const std::exception& error) {
		unloadModel();
		AppendLog("Stereo TensorRT model loading failed: " + QString(error.what()), "ERROR");
		return false;
	}
	sharedData->setStereoModelPath(QString::fromStdString(modelPath));
	sharedData->camStatus.stereoMatcherStatus->useGPU = useGPU;
	sharedData->camStatus.stereoMatcherStatus->stereoModelLoaded = true;
	
	qDebug() << ">> Stereo Matcher FFLO TensorRT loaded.";

	return true;
}

void IGEVStereoMatcherTRT::unloadModel() {
	Timer timer(readConfig("projDir").toStdString() + "output/cam_timer.log");
	timer.start("Unload Stereo Matcher FFLO TensorRT Model");
	freeDeviceBuffers();
	freeHostBuffers();

	this->bufferSizes.clear();
	this->bindingDims.clear();
	this->bindingTypes.clear();
	this->numInputs = 0;
	this->numOutputs = 0;
	inputIndices.clear();
	outputIndices.clear();

	// 1. 首先释放执行上下文
	if (context) {
		delete context;  // 或 delete context;（根据版本）
		context = nullptr;
	}

	// 2. 然后释放引擎
	if (engine) {
		delete engine;
		engine = nullptr;
	}

	// 3. 最后释放运行时
	if (runTime) {
		delete runTime;
		runTime = nullptr;
	}

	sharedData->camStatus.stereoMatcherStatus->stereoModelLoaded = false;
	qDebug() << "Stereo Matcher FFLO TensorRT model unloaded.";
}
void IGEVStereoMatcherTRT::compute(const cv::Mat& leftImage, const cv::Mat& rightImage,
	cv::Mat& disparity) {

	std::lock_guard<std::mutex> lock(m_mutex);  // 加锁保护推理过程
	if (!sharedData->camStatus.stereoMatcherStatus->stereoModelLoaded || !engine || !context) {
		disparity.release();
		AppendLog("Stereo TensorRT model is not loaded; inference skipped", "ERROR");
		return;
	}
	
    // 设置CPU亲和性为普通线程模式（0 到 n-2 核心），避免干扰实时线程（n-1 核心）
    setCpuAffinityForCurrentThread();
	
	Timer timer(readConfig("projDir").toStdString() + "output/cam_timer.log");
	timer.start("Stereo Matcher FFLO Model Inference");
	allocateDeviceBuffers();
	auto [leftImg, rightImg] = preprocess(leftImage, rightImage);
	cv::Mat leftBlob = cv::dnn::blobFromImage(leftImg, 1.0, leftImg.size(), cv::Scalar(0, 0, 0), true, false);
	cv::Mat rightBlob = cv::dnn::blobFromImage(rightImg, 1.0, rightImg.size(), cv::Scalar(0, 0, 0), true, false);
	/* 运行TensorRT Engine模型 */
	// 准备输入数据缓冲区
	std::vector<float> inputData;
	inputData.assign((float*)leftBlob.datastart, (float*)leftBlob.dataend);
	this->fillInputData(this->inputIndices[0], inputData.data(), this->bufferSizes[this->inputIndices[0]]);
	inputData.assign((float*)rightBlob.datastart, (float*)rightBlob.dataend);
	this->fillInputData(this->inputIndices[1], inputData.data(), this->bufferSizes[this->inputIndices[0]]);
	// 模型推理
	
	bool success = this->infer();
	// 读取输出数据
	std::vector<float> outputData(this->bufferSizes[this->outputIndices[0]] / sizeof(float));
	this->readOutputData(this->outputIndices[0], &outputData[0], this->bufferSizes[this->outputIndices[0]]);
	/* 输出图像后处理 */
	float* floatarr = outputData.data();
	disparity = cv::Mat(leftImg.size(), CV_32FC1, floatarr).clone();
	postprocess(disparity);
	
	// 释放GPU缓存，为其他模型使用GPU让出空间
	freeDeviceBuffers();
	timer.stop();
}

size_t IGEVStereoMatcherTRT::get_element_size(nvinfer1::DataType type) {
	switch (type) {
	case nvinfer1::DataType::kFLOAT:   return sizeof(float);
	case nvinfer1::DataType::kHALF:    return sizeof(__half);  // 现在__half已定义
	case nvinfer1::DataType::kINT8:    return sizeof(int8_t);
	case nvinfer1::DataType::kINT32:   return sizeof(int32_t);
	case nvinfer1::DataType::kBOOL:    return sizeof(bool);
	case nvinfer1::DataType::kUINT8:   return sizeof(uint8_t);
	case nvinfer1::DataType::kFP8:     return sizeof(uint8_t);  // FP8占用1字节 TRT 8.6+
	case nvinfer1::DataType::kBF16:    return 2;   // TRT 9+
	case nvinfer1::DataType::kINT64:   return 8;   // TRT 10+
	case nvinfer1::DataType::kINT4:    return 1;   // TRT 10+
	default:
		throw std::runtime_error("不支持的数据类型: " + std::to_string(static_cast<int>(type)));
	}
}

size_t IGEVStereoMatcherTRT::calculate_buffer_size(const nvinfer1::Dims& dims, nvinfer1::DataType type) {
	size_t size = 1;
	for (int i = 0; i < dims.nbDims; ++i) {
		size *= dims.d[i];
	}
	return size * get_element_size(type);
}

void IGEVStereoMatcherTRT::allocateDeviceBuffers() {

	//freeBuffers();

	if (!engine) {
		throw std::runtime_error("engine未初始化，无法分配缓冲区");
	}

	numInputs = 0;
	numOutputs = 0;
	//int numBindings = engine->getNbBindings();

	// 遍历所有绑定，收集信息并分配显存
	for (int i = 0; i < engine->getNbIOTensors(); ++i) { // engine->getNbBindings()
		
		// 分配设备内存
		void* buffer;
		cudaMalloc(&buffer, bufferSizes[i]);
		deviceBuffers.push_back(buffer);
	}
	
}

void IGEVStereoMatcherTRT::freeDeviceBuffers() {
	for (void* buffer : deviceBuffers) {
		if (buffer) {
			cudaFree(buffer);
		}
	}
	// 清空所有容器
	this->deviceBuffers.clear();

}

void IGEVStereoMatcherTRT::freeHostBuffers() {

	for (void* buffer : hostBuffers) {
		if (buffer) {
			free(buffer);
		}
	}
	// 清空所有容器
	this->hostBuffers.clear();
	
}


std::vector<int> IGEVStereoMatcherTRT::getInputIndices() const {
	std::vector<int> indices;
	for (int i = 0; i < this->engine->getNbIOTensors(); ++i) {
		const char* tensor_name = engine->getIOTensorName(i);
		if (this->engine->getTensorIOMode(tensor_name) == nvinfer1::TensorIOMode::kINPUT) {
			indices.push_back(i);
		}
	}
	return indices;
}

std::vector<int> IGEVStereoMatcherTRT::getOutputIndices() const {
	std::vector<int> indices;
	for (int i = 0; i < this->engine->getNbIOTensors(); ++i) {
		const char* tensor_name = engine->getIOTensorName(i);
		if (this->engine->getTensorIOMode(tensor_name) == nvinfer1::TensorIOMode::kOUTPUT) {
			indices.push_back(i);
		}
	}
	return indices;
}

bool IGEVStereoMatcherTRT::infer() {
	// 将输入数据复制到申请的对应显存中
	//auto inputIndices = this->getInputIndices();
	for (size_t i = 0; i < this->inputIndices.size(); ++i) {
		int binding_idx = this->inputIndices[i];
		cudaMemcpy(this->deviceBuffers[binding_idx], this->hostBuffers[binding_idx],
			bufferSizes[binding_idx], cudaMemcpyHostToDevice);
	}
	// 模型推理
	bool success = context->executeV2(deviceBuffers.data());
	if (!success) {
		std::cerr << "推理执行失败" << std::endl;
		return false;
	}
	for (size_t i = 0; i < this->outputIndices.size(); ++i) {
		int binding_idx = this->outputIndices[i];
		cudaMemcpy(this->hostBuffers[binding_idx], deviceBuffers[binding_idx],
			bufferSizes[binding_idx], cudaMemcpyDeviceToHost);
	}

	return true;
}

void IGEVStereoMatcherTRT::allocateHostBuffers() {
	//std::vector<void*> hostBuffers(this->deviceBuffers.size(), nullptr);
	hostBuffers.reserve(bufferSizes.size());
	for (size_t i = 0; i < this->bufferSizes.size(); ++i) {
		//hostBuffers[i] = malloc(this->bufferSizes[i]);
		this->hostBuffers.push_back(malloc(this->bufferSizes[i]));
		if (!hostBuffers.back()) {
			throw std::runtime_error("Cannot allocate stereo host buffer");
		}
	}
}

void IGEVStereoMatcherTRT::fillInputData(int inputIdx, const void* src, size_t bytes) {
	if (inputIdx < 0 || inputIdx >= this->hostBuffers.size()) throw std::out_of_range("输入索引越界");
	memcpy(this->hostBuffers[inputIdx], src, bytes);
}

void IGEVStereoMatcherTRT::readOutputData(int outputIdx, void* dst, size_t bytes) {
	if (outputIdx < 0 || outputIdx >= this->hostBuffers.size()) throw std::out_of_range("输出索引越界");
	memcpy(dst, this->hostBuffers[outputIdx], bytes);
}
#endif

#ifdef USE_ONNX
IGEVStereoMatcherONNX::~IGEVStereoMatcherONNX()
{
	if (sharedData->camStatus.stereoMatcherStatus->stereoModelLoaded)
		unloadModel();
	m_ortEnv.release();
	qDebug() << "IGEV ONNX Stereo Matcher Model unloaded.";
}
bool IGEVStereoMatcherONNX::loadModel(std::string modelPath, bool useGPU) {
	std::lock_guard<std::mutex> lock(m_mutex);  // 加锁保护模型加载过程，防止多线程同时加载模型导致资源冲突
    
	// 设置CPU亲和性为普通线程模式（0 到 n-2 核心），避免干扰实时线程（n-1 核心）
    setCpuAffinityForCurrentThread();

	if (sharedData->camStatus.stereoMatcherStatus->stereoModelLoaded) {
		if ((modelPath == sharedData->getStereoModelPath()) && 
			(useGPU == sharedData->camStatus.stereoMatcherStatus->useGPU)) {
			qDebug() << "IGEV ONNX Model already loaded.";
			return true;  // 已加载相同模型，无需重新加载
		}
		qDebug() << "Unloading current ONNX model before loading new one.";
		unloadModel();
	}
	QMap<DLEngine, std::vector<QString>> modelChoices = sharedData->getStereoModelChoices();
	std::vector<QString> modelChoicesONNX = modelChoices.contains(DLEngine::ONNX) ? 
		modelChoices[DLEngine::ONNX] : std::vector<QString>();
	if (std::find(modelChoicesONNX.begin(), modelChoicesONNX.end(),
		modelPath) == modelChoicesONNX.end())
	{
		AppendLog("Model file not found in available model files.", "INFO");
		return false;
	}
	AppendLog("Loading Stereo Match FFLO ONNX model: " + QString::fromStdString(modelPath), "INFO");

	Timer timer(readConfig("projDir").toStdString() + "output/cam_timer.log");
	timer.start("Load Stereo Matcher FFLO Model - ONNX - " + std::string(useGPU ? "GPU" : "CPU") + " - " +
		std::filesystem::path(modelPath).filename().string());
	if (useGPU) {
		try {
			// 未编译CUDA EP的ORT构建直接调用会崩溃而非抛异常，故先查询可用后端再调用。
			const auto availableProviders = Ort::GetAvailableProviders();
			if (std::find(availableProviders.begin(), availableProviders.end(),
				"CUDAExecutionProvider") == availableProviders.end()) {
				throw std::runtime_error("CUDA execution provider unavailable in this ONNXRuntime build");
			}
			OrtCUDAProviderOptions cudaOption;
			cudaOption.cudnn_conv_algo_search = OrtCudnnConvAlgoSearchDefault;/*!< 这个不能改 */
			cudaOption.device_id = 0;
			cudaOption.arena_extend_strategy = 1;/*!< 这个不能改 */
			cudaOption.gpu_mem_limit = SIZE_MAX;
			cudaOption.do_copy_in_default_stream = 1;
			ortSessionOptions.SetGraphOptimizationLevel(ORT_ENABLE_ALL);
			ortSessionOptions.AppendExecutionProvider_CUDA(cudaOption);  // use GPU
			qDebug() << "Inference Device (Stereo Match FFLO): GPU";
		}
		catch (const std::exception& e) {
			std::string errstr = std::string(e.what());
			// 回退到CPU
			useGPU = false;
			qDebug() << "CUDA provider not available! Falling back to CPU execution provider. ";
			qDebug() << errstr;
		}
	}
	if (!useGPU) {
		qDebug() << "Inference Device (Stereo Match FFLO): CPU";
	}

#ifdef _WIN32
	std::wstring widestr = std::wstring(modelPath.begin(), modelPath.end());
	m_ortSession = Ort::Session(this->m_ortEnv, widestr.c_str(), ortSessionOptions);
#else
	m_ortSession = Ort::Session(this->m_ortEnv, modelPath.c_str(), ortSessionOptions);
#endif
	if (!m_ortSession) {
		qDebug() << "Stereo Match FFLO ONNX model failed to load! ";
		return false;
	}
	sharedData->setStereoModelPath(QString::fromStdString(modelPath));
	sharedData->camStatus.stereoMatcherStatus->useGPU = useGPU;
	sharedData->camStatus.stereoMatcherStatus->stereoModelLoaded = true;
	qDebug() << ">> Stereo Match FFLO ONNX model loaded.";
	return true;
}
void IGEVStereoMatcherONNX::unloadModel() {
	Timer timer(readConfig("projDir").toStdString() + "output/cam_timer.log");
	timer.start("Unload IGEV Stereo Matcher FFLO ONNX Model");
	// 释放会话
	m_ortSession.release();
	ortSessionOptions.release();

	sharedData->camStatus.stereoMatcherStatus->stereoModelLoaded = false;
	qDebug() << "IGEV Stereo Matcher ONNX model unloaded.";
}

void IGEVStereoMatcherONNX::compute(const cv::Mat& leftImage, const cv::Mat& rightImage, cv::Mat& disparity) {
	std::lock_guard<std::mutex> lock(m_mutex);  // 加锁保护推理过程
	
    // 设置CPU亲和性为普通线程模式（0 到 n-2 核心），避免干扰实时线程（n-1 核心）
    setCpuAffinityForCurrentThread();
	
	//Mat[H, W, C] -> Tensor[B, C, H, W]
	Timer timer(readConfig("projDir").toStdString() + "output/cam_timer.log");
	timer.start("Stereo Matcher FFLO ONNX Model Inference");
	auto [leftImg, rightImg] = preprocess(leftImage, rightImage);
	cv::Mat leftBlob = cv::dnn::blobFromImage(leftImg, 1.0, leftImg.size(), cv::Scalar(0, 0, 0), true, false);
	cv::Mat rightBlob = cv::dnn::blobFromImage(rightImg, 1.0, rightImg.size(), cv::Scalar(0, 0, 0), true, false);
	// 准备输入缓冲区
	std::vector<int64_t> inputTensorShape = { 1, 3, leftImg.rows, leftImg.cols };
	size_t inputTensorSize = 3 * leftImg.rows * leftImg.cols;
	Ort::MemoryInfo ortMemoryInfo = Ort::MemoryInfo::CreateCpu(OrtAllocatorType::OrtDeviceAllocator, OrtMemType::OrtMemTypeDefault);
	Ort::Value leftTensor = Ort::Value::CreateTensor<float>(ortMemoryInfo, (float*)leftBlob.data, inputTensorSize, inputTensorShape.data(), inputTensorShape.size());
	Ort::Value rightTensor = Ort::Value::CreateTensor<float>(ortMemoryInfo, (float*)rightBlob.data, inputTensorSize, inputTensorShape.data(), inputTensorShape.size());
	std::vector<Ort::Value> ortInputs;
	ortInputs.push_back(std::move(leftTensor));
	ortInputs.push_back(std::move(rightTensor));
	std::vector<const char*> input_node_names = { "leftImage","rightImage" };
	std::vector<const char*> output_node_names = { "disparity" };
	// 执行推理
	std::vector<Ort::Value> dispTensors =
		m_ortSession.Run(
			Ort::RunOptions{ nullptr },
			input_node_names.data(),
			ortInputs.data(),
			2,
			output_node_names.data(),
			1);
	// 输出后处理：读取缓冲区，还原成cv::Mat图像
	float* floatarr = dispTensors[0].GetTensorMutableData<float>();
	disparity = cv::Mat(leftImage.size(), CV_32FC1, floatarr);
	postprocess(disparity);
}
#endif  // USE_ONNX

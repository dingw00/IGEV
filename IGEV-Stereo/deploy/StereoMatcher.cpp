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
#include "StereoModelIO.h"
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
		// 先核对输入/输出数量、名称、数据类型和静态维度，避免错误模型进入缓冲区分配阶段。
		if (inputIndices.size() != 2 || outputIndices.size() != 1)
			throw std::runtime_error("Stereo TensorRT engine must have two inputs and one output");
		std::vector<std::string> inputNames;
		for (int index : inputIndices) inputNames.emplace_back(engine->getIOTensorName(index));
		const auto order = stereoInputIndices(inputNames);
		const auto originalInputs = inputIndices;
		inputIndices = {originalInputs[order[0]], originalInputs[order[1]]};
		if (std::string(engine->getIOTensorName(outputIndices[0])) != "disparity")
			throw std::runtime_error("Stereo TensorRT output must be named disparity");
		for (size_t index = 0; index < bindingDims.size(); ++index) {
			if (bindingTypes[index] != nvinfer1::DataType::kFLOAT)
				throw std::runtime_error("Stereo TensorRT engine requires FP32 input and output tensors");
			for (int dimension = 0; dimension < bindingDims[index].nbDims; ++dimension) {
				if (bindingDims[index].d[dimension] <= 0)
					throw std::runtime_error("Stereo TensorRT engine requires fixed positive tensor dimensions");
			}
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
	auto [leftImg, rightImg] = preprocess(leftImage, rightImage);
	// 模型采用固定尺寸；这里用预处理后的补边尺寸校验 engine 的静态 I/O 契约。
	const std::vector<int64_t> expectedInput = {1, 3, leftImg.rows, leftImg.cols};
	const std::vector<int64_t> expectedOutput = {1, 1, leftImg.rows, leftImg.cols};
	for (int index : inputIndices) {
		const auto& dims = bindingDims[index];
		if (!stereoShapeMatches(std::vector<int64_t>(dims.d, dims.d + dims.nbDims), expectedInput))
			throw std::runtime_error("Stereo TensorRT input dimensions do not match padded images");
	}
	const auto& outputDims = bindingDims[outputIndices[0]];
	const std::vector<int64_t> outputShape(outputDims.d, outputDims.d + outputDims.nbDims);
	if (!stereoShapeMatches(outputShape, expectedOutput) &&
		!stereoShapeMatches(outputShape, {1, leftImg.rows, leftImg.cols}))
		throw std::runtime_error("Stereo TensorRT output dimensions do not match padded images");
	cv::Mat leftBlob = cv::dnn::blobFromImage(leftImg, 1.0, leftImg.size(), cv::Scalar(0, 0, 0), true, false);
	cv::Mat rightBlob = cv::dnn::blobFromImage(rightImg, 1.0, rightImg.size(), cv::Scalar(0, 0, 0), true, false);
	// 输入名称、类型和尺寸均通过检查后才申请显存，降低校验失败时留下资源的风险。
	allocateDeviceBuffers();
	/* 运行TensorRT Engine模型 */
	// 准备输入数据缓冲区
	std::vector<float> inputData;
	inputData.assign((float*)leftBlob.datastart, (float*)leftBlob.dataend);
	this->fillInputData(this->inputIndices[0], inputData.data(), this->bufferSizes[this->inputIndices[0]]);
	inputData.assign((float*)rightBlob.datastart, (float*)rightBlob.dataend);
	this->fillInputData(this->inputIndices[1], inputData.data(), this->bufferSizes[this->inputIndices[1]]);
	// 模型推理
	
	bool success = this->infer();
	if (!success) {
		freeDeviceBuffers();
		disparity.release();
		throw std::runtime_error("Stereo TensorRT inference failed");
	}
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
		void* buffer = nullptr;
		const cudaError_t status = cudaMalloc(&buffer, bufferSizes[i]);
		if (status != cudaSuccess) {
			// 本轮可能已分配部分缓冲区；失败时先统一释放，再向调用方报告 CUDA 错误。
			freeDeviceBuffers();
			throw std::runtime_error(std::string("Cannot allocate stereo GPU buffer: ") + cudaGetErrorString(status));
		}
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
		// 复制任一输入失败都返回 false，由 compute 负责释放显存并上报推理失败。
		if (cudaMemcpy(this->deviceBuffers[binding_idx], this->hostBuffers[binding_idx],
			bufferSizes[binding_idx], cudaMemcpyHostToDevice) != cudaSuccess) return false;
	}
	// 模型推理
	bool success = context->executeV2(deviceBuffers.data());
	if (!success) {
		std::cerr << "推理执行失败" << std::endl;
		return false;
	}
	for (size_t i = 0; i < this->outputIndices.size(); ++i) {
		int binding_idx = this->outputIndices[i];
		if (cudaMemcpy(this->hostBuffers[binding_idx], deviceBuffers[binding_idx],
			bufferSizes[binding_idx], cudaMemcpyDeviceToHost) != cudaSuccess) return false;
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
	// 重置 ONNX Runtime RAII 对象，释放会话和对应的会话配置资源。
	m_ortSession = Ort::Session{ nullptr };
	ortSessionOptions = Ort::SessionOptions{};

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
	// 导出模型可能采用不同的左右目输入命名；校验数量后按名称重排输入张量。
	if (m_ortSession.GetInputCount() != 2 || m_ortSession.GetOutputCount() != 1)
		throw std::runtime_error("Stereo ONNX model must have two inputs and one output");
	Ort::AllocatorWithDefaultOptions allocator;
	std::vector<std::string> inputNames;
	for (size_t index = 0; index < 2; ++index) {
		inputNames.emplace_back(m_ortSession.GetInputNameAllocated(index, allocator).get());
		auto typeInfo = m_ortSession.GetInputTypeInfo(index);
		auto info = typeInfo.GetTensorTypeAndShapeInfo();
		if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
			!stereoShapeMatches(info.GetShape(), inputTensorShape))
			throw std::runtime_error("Stereo ONNX input type or dimensions do not match padded images");
	}
	const auto order = stereoInputIndices(inputNames);
	std::vector<const char*> input_node_names = { inputNames[order[0]].c_str(), inputNames[order[1]].c_str() };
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
		// 在读取视差数据前检查输出类型和形状，避免将不兼容内存解释为 FP32 图像。
	const auto outputInfo = dispTensors[0].GetTensorTypeAndShapeInfo();
	const auto outputShape = outputInfo.GetShape();
	if (outputInfo.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
		(!stereoShapeMatches(outputShape, {1, 1, leftImg.rows, leftImg.cols}) &&
		 !stereoShapeMatches(outputShape, {1, leftImg.rows, leftImg.cols})))
		throw std::runtime_error("Stereo ONNX output type or dimensions do not match padded images");
	float* floatarr = dispTensors[0].GetTensorMutableData<float>();
	// 复制 ONNX Runtime 管理的输出内存，避免 dispTensors 离开作用域后 cv::Mat 悬空。
	disparity = cv::Mat(leftImg.size(), CV_32FC1, floatarr).clone();
	postprocess(disparity);
}
#endif  // USE_ONNX

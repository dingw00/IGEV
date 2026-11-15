/****  Copyright (c) 2026-2026 HongYun Tech. All rights reserved.  ****
 * \文件名    StereoMatcher.h
 * \功能描述  StereoMatcher 类声明，双目匹配器
 *
 * \创建者    dingw
 * \日期      May 2026
 *
 * \TODO
 * \修改日志
 * 20261026  dingw  初始化TensorRT runtime、engine、context指针及输入输出计数，避免使用未初始化状态。（gen by GPT）
 * 20260919  dingw  删除TensorRT相关库的#pragma comment(lib, ...)语句，统一改为在Setting.h中按_MSC_VER条件编译。
 * 20260702  dingw  通过USE_TENSORRT宏定义控制是否加载TensorRT相关库，以支持在没有TensorRT的
 *                  环境下通过编译和运行。
 * 20260528  dingw  Deleted member variables including modelPath, modelLoaded, and
 *			        modelChoicesONNX/modelChoicesTRT (moved to SharedData).
 * 07May2026 dingw  Initial creation.
 *********************************************************************/
#pragma once
#include "Setting.h"
 //控制ONNX Runtime和TensorRT的使用
#ifdef USE_TENSORRT
#include <NvOnnxParser.h>
#include <NvInfer.h>
#include <cuda_runtime_api.h>
#include <cuda_fp16.h>
#include "logging.h"
#endif // USE_TENSORRT
#ifdef USE_ONNX
#include <onnxruntime_cxx_api.h>
#endif // USE_ONNX

#include "CamUtils.h"
#include "Utils.h"
#include "Stereo.h"
#include <iostream>
#include <fstream>
#include <vector>
#include <filesystem>
#include "../Common/SharedData.h"
/////////////////////////////////////// IGEV-Stereo ///////////////////////////////////////////

/**
* @brief IGEV-Stereo立体匹配算法视差预测，满足输入为左右图像且输出为视差图的
* End to End 立体匹配模型通用，onnxruntime = 1.18.1, 其他版本推理速度异常
*/
class IGEVStereoMatcher {
public:
    IGEVStereoMatcher(SharedData* sharedData);
    virtual ~IGEVStereoMatcher();

public:
    /**
    * @brief 配置环境并加载立体匹配模型
    * @throw std::runtime_error 模型加载失败
    */
    virtual bool loadModel(std::string modelPath, bool useGPU) = 0;
    virtual void unloadModel() = 0;
	//bool isModelLoaded() const { return m_modelLoaded.load(); }
    //std::string getModelPath();

    /**
        * \brief 输入图像预处理.
        *
        * \param [in/out] leftImage
        * \param [in/out] rightImage
        */
    std::pair<cv::Mat, cv::Mat> preprocess(const cv::Mat& leftImage, const cv::Mat& rightImage);
    /**
     * \brief 输出视差后处理
     *
     * \param disparity
     * \return
     */
    void postprocess(cv::Mat& disparity);
    /**
    * @brief IGEVStereoMatcher-Stereo立体匹配算法生成视差
    * @param [in]  leftImage  极线校正后的左图, CV_8UC3
    * @param [in]  rightImage 极线校正后的右图, CV_8UC3
    * @param [out] disparity  左图浮点类型视差, CV_32FC1
    */
    virtual void compute(const cv::Mat& leftImage, const cv::Mat& rightImage,
        cv::Mat& disparity) = 0;

    //virtual void compute(const std::vector<cv::Mat>& leftImages, const std::vector<cv::Mat>& rightImages,
    //    std::vector<cv::Mat>& disparitys) = 0;

private:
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
    /**
        * \brief 输入图像预处理
        *
        * \param leftImage[in/out] 极线校正后的左图
        * \param rightImage[in/out] 极线校正后的右图
        */    

protected:
    SharedData* sharedData;
    std::mutex m_mutex;
    /*std::string m_modelPath;
	bool m_useGPU = true;*/
    std::vector<int> m_pad;
};

#ifdef USE_TENSORRT
/* 使用TENSORRT加载和运行双目匹配模型的实现类 */
class IGEVStereoMatcherTRT : public IGEVStereoMatcher {
private:
    sample::Logger logger;  // Logger头文件在tensorrt/samples/common
    nvinfer1::IRuntime* runTime = nullptr;
    nvinfer1::IExecutionContext* context = nullptr;
    nvinfer1::ICudaEngine* engine = nullptr;
    // 存储所有绑定的信息
    std::vector<size_t> bufferSizes;   // 模型输入输出缓冲区的大小
    std::vector<nvinfer1::Dims> bindingDims;  //  模型输入输出张量的维度
    std::vector<nvinfer1::DataType> bindingTypes;  // 模型输入输出张量的数据类型
    int numInputs = 0;  // 输入张量的个数
    int numOutputs = 0; // 输出张量的个数
    std::vector<int> inputIndices;  // 模型输入张量的索引
    std::vector<int> outputIndices;  // 模型输出张量的索引
    std::vector<void*> deviceBuffers;  // 设备端GPU缓冲区
    std::vector<void*> hostBuffers;  // 主机端CPU缓冲区	

public:
    IGEVStereoMatcherTRT(SharedData* sharedData) : IGEVStereoMatcher(sharedData) {};
    ~IGEVStereoMatcherTRT();
    bool loadModel(std::string modelPath, bool useGPU = true);
    void unloadModel();
    void compute(const cv::Mat& leftImage, const cv::Mat& rightImage,
        cv::Mat& disparity) override;
    //void compute(const std::vector<cv::Mat>& leftImages, const std::vector<cv::Mat>& rightImages,
    //    std::vector<cv::Mat>& disparitys) override;
private:
    /**
    * 辅助方法：反序列化TensorRT引擎
    *
    */
    void deserializeCudaEngine(std::string modelPath);
    
    /**
    * \brief 辅助方法：获取模型输入张量的索引
    *
    * \return 索引的数组容器
    */
    std::vector<int> getInputIndices() const;
    /**
        * \brief 辅助方法：获取模型输出张量的索引
        *
        * \return 索引的数组容器
        */
    std::vector<int> getOutputIndices() const;

    /**
        * 辅助方法：计算数据类型大小
        *
        * \param type [in] nvinfer1::DataType数据类型
        * \return 数据类型大小
        */
    size_t get_element_size(nvinfer1::DataType type);

    /**
        * 辅助方法：计算缓冲区大小的辅助函数
        * \param dims [in] 张量维度
        * \param type [in] nvinfer1::DataType数据类型
        *
        * \return 缓冲区大小
        */
    size_t calculate_buffer_size(const nvinfer1::Dims& dims, nvinfer1::DataType type);

    /**
    * \brief 分配GPU设备缓冲区。首先释放之前的缓冲区，然后根据模型的输入输出张量信
    * 息分配相应的显存。
    *
    */
    void allocateDeviceBuffers();
    void freeDeviceBuffers();
    void freeHostBuffers();
    /**
        * \brief 分配主机缓冲区。根据模型的各IO缓冲区的大小动态分配内存并将其存储在
        * hostBuffers数组容器中。
        *
        */
    void allocateHostBuffers();

    /**
        * \brief 模型推理
        */
    bool infer();
    /**
        * \brief 将输入数据复制到主机缓冲区
        *
        * \param [in] inputIdx 模型的IO索引
        * \param [in] src 输入数据的缓冲区地址
        * \param [in] bytes 输入数据的字节数
        */
    void fillInputData(int inputIdx, const void* src, size_t bytes);

    /**
        * \brief 从主机缓冲区读取输出数据
        *
        * \param [in] outputIdx 模型的IO索引
        * \param [in] dst 输出数据的目标缓冲区地址
        * \param [in] bytes 输出数据的字节数
        */
    void readOutputData(int outputIdx, void* dst, size_t bytes);

};
#endif // USE_TENSORRT

#ifdef USE_ONNX
/* 使用ONNXRUNTIME加载和运行双目匹配模型的实现类 */
class IGEVStereoMatcherONNX : public IGEVStereoMatcher {
private:
    Ort::Env m_ortEnv = Ort::Env(OrtLoggingLevel::ORT_LOGGING_LEVEL_ERROR, "IGEV-Stereo");
	Ort::Session m_ortSession{ nullptr };
    Ort::SessionOptions ortSessionOptions;
public:
    IGEVStereoMatcherONNX(SharedData* sharedData) : IGEVStereoMatcher(sharedData) { };
    ~IGEVStereoMatcherONNX();
    bool loadModel(std::string modelPath, bool useGPU = true);
    void unloadModel();
    void compute(const cv::Mat& leftImage, const cv::Mat& rightImage,
        cv::Mat& disparity) override;
    //void compute(const std::vector<cv::Mat>& leftImages, const std::vector<cv::Mat>& rightImages,
    //    std::vector<cv::Mat>& disparitys) override;
};
#endif


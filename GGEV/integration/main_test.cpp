#include <opencv2/opencv.hpp>
#include <iostream>
#include <string>
#include <vector>
#include <filesystem>
#include <algorithm>
#include <cctype>
#include <chrono>
#include <iomanip>

// 项目已有头文件
#include "stereo.h"
#include "../utils/forTest.h"

namespace fs = std::filesystem;

// -------------------------- 配置参数 --------------------------

const std::string INPUT_IMAGE_DIR =
"C:/Users/bandari/Desktop/3.20";

const std::string OUTPUT_DIR =
"C:/Users/bandari/Desktop/3.20/output";

const std::string ONNX_MODEL =
"C:/Users/bandari/Desktop/teaPluckingV3.1/stereoVision/models/GGEV_it16_1280_1024.onnx";

const std::string STEREO_YML =
"C:/Users/bandari/Desktop/M134-f60-B42-0-25001.yml";

// 模型要求的单目输入尺寸
const cv::Size MODEL_INPUT_SIZE(1280, 1024);

// 原始双目拼接图尺寸：左图1280×1024 + 右图1280×1024
const cv::Size STEREO_INPUT_SIZE(2560, 1024);

// 左右目、翻转设置
//
// 正常排列：左目 | 右目
const int RECTIFY_FLIP_FLAG = 0;

// 如果输入实际是：右目 | 左目
// 改成：
// const int RECTIFY_FLIP_FLAG = FLIP_L_R;

// -------------------------- 判断是否为支持的图片 --------------------------

bool isImageFile(const fs::path& filePath)
{
    std::string ext = filePath.extension().string();

    std::transform(
        ext.begin(),
        ext.end(),
        ext.begin(),
        [](unsigned char c)
        {
            return static_cast<char>(std::tolower(c));
        });

    return ext == ".jpg" ||
        ext == ".jpeg" ||
        ext == ".bmp" ||
        ext == ".png" ||
        ext == ".tif" ||
        ext == ".tiff";
}

// -------------------------- 打印视差统计 --------------------------

void printDisparityInfo(const cv::Mat& disp)
{
    if (disp.empty())
    {
        return;
    }

    cv::Mat dispFloat;

    if (disp.type() == CV_32FC1)
    {
        dispFloat = disp.clone();
    }
    else
    {
        disp.convertTo(dispFloat, CV_32FC1);
    }

    // 检测NaN
    cv::Mat nanMask = dispFloat != dispFloat;
    int nanCount = cv::countNonZero(nanMask);

    // 后续统计前将NaN替换为0
    cv::patchNaNs(dispFloat, 0.0f);

    double minDisp = 0.0;
    double maxDisp = 0.0;

    cv::minMaxLoc(
        dispFloat,
        &minDisp,
        &maxDisp);

    cv::Mat positiveMask = dispFloat > 0.0f;

    int positiveCount =
        cv::countNonZero(positiveMask);

    double positiveRatio = 0.0;

    if (dispFloat.total() > 0)
    {
        positiveRatio =
            100.0 *
            static_cast<double>(positiveCount) /
            static_cast<double>(dispFloat.total());
    }

    std::cout
        << "Disparity size: "
        << disp.cols
        << " x "
        << disp.rows
        << std::endl;

    std::cout
        << "Disparity type: "
        << disp.type()
        << " (CV_32FC1 = "
        << CV_32FC1
        << ")"
        << std::endl;

    std::cout
        << "Disparity range: "
        << minDisp
        << " ~ "
        << maxDisp
        << std::endl;

    std::cout
        << "NaN count: "
        << nanCount
        << std::endl;

    std::cout
        << "Positive disparity pixels: "
        << positiveCount
        << " / "
        << dispFloat.total()
        << std::endl;

    std::cout
        << "Positive disparity ratio: "
        << positiveRatio
        << "%"
        << std::endl;
}

// -------------------------- 主函数 --------------------------

int main(int argc, char** argv)
{
    using Clock = std::chrono::steady_clock;

    // 计算两个时间点之间的毫秒数
    auto elapsedMs =
        [](const Clock::time_point& start,
            const Clock::time_point& end) -> double
        {
            return std::chrono::duration<double, std::milli>(
                end - start).count();
        };

    // 统一设置时间输出格式
    std::cout
        << std::fixed
        << std::setprecision(3);

    const auto programStart = Clock::now();

    // ========================================================
    // 时间统计变量
    // ========================================================

    double totalImageReadMs = 0.0;
    double totalRawSaveMs = 0.0;
    double totalRectificationMs = 0.0;
    double totalRectifiedSaveMs = 0.0;
    double totalEpipolarCheckMs = 0.0;
    double totalInferenceMs = 0.0;
    double totalDisparityStatisticsMs = 0.0;
    double totalDisparitySaveMs = 0.0;
    double totalColorDisparityMs = 0.0;
    double totalReprojectionMs = 0.0;
    double totalPointCloudSaveMs = 0.0;
    double totalPerImageMs = 0.0;

    // ========================================================
    // 1. 初始化模型和标定参数
    // ========================================================

    std::cout
        << "=== Step 1: Initializing Model and Params ==="
        << std::endl;

    const auto initializationStart = Clock::now();

    stereo::IGEV igev;
    stereo::StereoParams spa;
    stereo::EpipolarRectification rectifier;

    // --------------------------------------------------------
    // 1.1 检查模型文件
    // --------------------------------------------------------

    if (!fs::exists(ONNX_MODEL))
    {
        std::cerr
            << "Error: Model not found at: "
            << ONNX_MODEL
            << std::endl;

        return -1;
    }

    // --------------------------------------------------------
    // 1.2 加载ONNX模型
    // --------------------------------------------------------

    double modelLoadMs = 0.0;

    try
    {
        std::cout
            << "Loading ONNX model..."
            << std::endl;

        const auto start = Clock::now();

        igev.loadONNXModel(ONNX_MODEL);

        const auto end = Clock::now();
        modelLoadMs = elapsedMs(start, end);

        std::cout
            << "Model loaded successfully."
            << std::endl;

        std::cout
            << "[TIME] ONNX model loading: "
            << modelLoadMs
            << " ms"
            << std::endl;
    }
    catch (const std::exception& e)
    {
        std::cerr
            << "Exception during model loading: "
            << e.what()
            << std::endl;

        return -1;
    }

    // --------------------------------------------------------
    // 1.3 检查标定文件
    // --------------------------------------------------------

    if (!fs::exists(STEREO_YML))
    {
        std::cerr
            << "Error: Stereo YAML not found at: "
            << STEREO_YML
            << std::endl;

        return -1;
    }

    // --------------------------------------------------------
    // 1.4 加载双目标定参数
    // --------------------------------------------------------

    double stereoParameterLoadMs = 0.0;

    try
    {
        std::cout
            << "Loading stereo parameters..."
            << std::endl;

        const auto start = Clock::now();

        spa.loadStereoYAMLFile(STEREO_YML);

        const auto end = Clock::now();
        stereoParameterLoadMs = elapsedMs(start, end);

        std::cout
            << "[TIME] Stereo parameter loading: "
            << stereoParameterLoadMs
            << " ms"
            << std::endl;
    }
    catch (const std::exception& e)
    {
        std::cerr
            << "Exception during stereo parameter loading: "
            << e.what()
            << std::endl;

        return -1;
    }

    if (spa.empty())
    {
        std::cerr
            << "Error: Stereo parameters are empty."
            << std::endl;

        return -1;
    }

    std::cout
        << "Stereo parameters loaded successfully."
        << std::endl;

    std::cout
        << "Calibration image size: "
        << spa.imgsz.width
        << " x "
        << spa.imgsz.height
        << std::endl;

    std::cout
        << "Focal length: "
        << spa.f
        << " px"
        << std::endl;

    std::cout
        << "Baseline: "
        << spa.b
        << " mm"
        << std::endl;

    if (spa.Q.empty())
    {
        std::cerr
            << "Error: Q matrix is empty."
            << std::endl;

        return -1;
    }

    // --------------------------------------------------------
    // 1.5 初始化极线校正模块
    // --------------------------------------------------------

    double rectifierInitializationMs = 0.0;

    try
    {
        const auto start = Clock::now();

        rectifier.loadStereoParams(spa);

        const auto end = Clock::now();
        rectifierInitializationMs = elapsedMs(start, end);

        std::cout
            << "[TIME] Rectifier initialization: "
            << rectifierInitializationMs
            << " ms"
            << std::endl;
    }
    catch (const std::exception& e)
    {
        std::cerr
            << "Exception during rectifier initialization: "
            << e.what()
            << std::endl;

        return -1;
    }

    if (rectifier.empty())
    {
        std::cerr
            << "Error: Epipolar rectifier is empty."
            << std::endl;

        return -1;
    }

    std::cout
        << "Epipolar rectification initialized successfully."
        << std::endl;

    const auto initializationEnd = Clock::now();

    const double initializationTotalMs =
        elapsedMs(initializationStart, initializationEnd);

    std::cout
        << "[TIME] Total initialization: "
        << initializationTotalMs
        << " ms"
        << std::endl;

    // ========================================================
    // 2. 扫描输入目录
    // ========================================================

    std::cout
        << "\n=== Step 2: Scanning Input Directory ==="
        << std::endl;

    const auto directoryScanStart = Clock::now();

    if (!fs::exists(INPUT_IMAGE_DIR))
    {
        std::cerr
            << "Error: Input directory does not exist: "
            << INPUT_IMAGE_DIR
            << std::endl;

        return -1;
    }

    std::vector<fs::path> imageFiles;

    for (const auto& entry :
        fs::directory_iterator(INPUT_IMAGE_DIR))
    {
        if (!entry.is_regular_file())
        {
            continue;
        }

        if (isImageFile(entry.path()))
        {
            imageFiles.push_back(entry.path());
        }
    }

    // 按文件名排序，保证处理顺序稳定
    std::sort(
        imageFiles.begin(),
        imageFiles.end());

    const auto directoryScanEnd = Clock::now();

    const double directoryScanMs =
        elapsedMs(directoryScanStart, directoryScanEnd);

    std::cout
        << "[TIME] Directory scanning: "
        << directoryScanMs
        << " ms"
        << std::endl;

    if (imageFiles.empty())
    {
        std::cout
            << "No images found."
            << std::endl;

        return 0;
    }

    std::cout
        << "Found "
        << imageFiles.size()
        << " stereo images."
        << std::endl;

    // ========================================================
    // 3. 创建总输出目录
    // ========================================================

    const auto outputDirectoryStart = Clock::now();

    fs::create_directories(OUTPUT_DIR);

    const auto outputDirectoryEnd = Clock::now();

    const double outputDirectoryCreationMs =
        elapsedMs(outputDirectoryStart, outputDirectoryEnd);

    std::cout
        << "[TIME] Output directory creation: "
        << outputDirectoryCreationMs
        << " ms"
        << std::endl;

    // ========================================================
    // 4. 循环处理所有图像
    // ========================================================

    int picCount = 0;
    int successCount = 0;

    for (const auto& filePath : imageFiles)
    {
        picCount++;

        const auto imageProcessStart = Clock::now();

        // 本张图片的时间统计
        double imageReadMs = 0.0;
        double rawSaveMs = 0.0;
        double rectificationMs = 0.0;
        double rectifiedSaveMs = 0.0;
        double epipolarCheckMs = 0.0;
        double inferenceMs = 0.0;
        double disparityStatisticsMs = 0.0;
        double disparitySaveMs = 0.0;
        double colorDisparityMs = 0.0;
        double reprojectionMs = 0.0;
        double pointCloudSaveMs = 0.0;

        std::cout
            << "\n========================================"
            << std::endl;

        std::cout
            << "["
            << picCount
            << "/"
            << imageFiles.size()
            << "] Processing: "
            << filePath.filename().string()
            << std::endl;

        // ----------------------------------------------------
        // 4.1 读取2560×1024双目拼接图
        // ----------------------------------------------------

        cv::Mat frame;

        {
            const auto start = Clock::now();

            frame = cv::imread(
                filePath.string(),
                cv::IMREAD_COLOR);

            const auto end = Clock::now();

            imageReadMs = elapsedMs(start, end);
        }

        std::cout
            << "[TIME] 1. Image reading: "
            << imageReadMs
            << " ms"
            << std::endl;

        if (frame.empty())
        {
            std::cerr
                << "Error: Failed to read image."
                << std::endl;

            continue;
        }

        std::cout
            << "Input stereo size: "
            << frame.cols
            << " x "
            << frame.rows
            << std::endl;

        if (frame.size() != STEREO_INPUT_SIZE)
        {
            std::cerr
                << "Error: Expected stereo image size "
                << STEREO_INPUT_SIZE.width
                << " x "
                << STEREO_INPUT_SIZE.height
                << ", but received "
                << frame.cols
                << " x "
                << frame.rows
                << std::endl;

            continue;
        }

        // ----------------------------------------------------
        // 4.2 创建结果目录并保存原始图像
        // ----------------------------------------------------

        std::string stem =
            filePath.stem().string();

        std::string resPath =
            OUTPUT_DIR + "/" + stem;

        {
            const auto start = Clock::now();

            fs::create_directories(resPath);

            cv::imwrite(
                resPath + "/" +
                stem + "_stereo_raw.png",
                frame);

            const auto end = Clock::now();

            rawSaveMs = elapsedMs(start, end);
        }

        std::cout
            << "[TIME] 2. Output directory and raw image saving: "
            << rawSaveMs
            << " ms"
            << std::endl;

        // ----------------------------------------------------
        // 4.3 极线校正
        // ----------------------------------------------------

        cv::Mat imgLeft;
        cv::Mat imgRight;

        try
        {
            const auto start = Clock::now();

            rectifier.rectifyImage(
                frame,
                imgLeft,
                imgRight,
                RECTIFY_FLIP_FLAG);

            const auto end = Clock::now();

            rectificationMs = elapsedMs(start, end);
        }
        catch (const std::exception& e)
        {
            std::cerr
                << "Epipolar rectification error: "
                << e.what()
                << std::endl;

            continue;
        }

        std::cout
            << "[TIME] 3. Epipolar rectification: "
            << rectificationMs
            << " ms"
            << std::endl;

        if (imgLeft.empty() || imgRight.empty())
        {
            std::cerr
                << "Error: Rectified stereo images are empty."
                << std::endl;

            continue;
        }

        std::cout
            << "Rectified left size: "
            << imgLeft.cols
            << " x "
            << imgLeft.rows
            << std::endl;

        std::cout
            << "Rectified right size: "
            << imgRight.cols
            << " x "
            << imgRight.rows
            << std::endl;

        if (imgLeft.size() != MODEL_INPUT_SIZE ||
            imgRight.size() != MODEL_INPUT_SIZE)
        {
            std::cerr
                << "Error: Rectified image size does not match "
                << "the ONNX input size."
                << std::endl;

            std::cerr
                << "Expected: "
                << MODEL_INPUT_SIZE.width
                << " x "
                << MODEL_INPUT_SIZE.height
                << std::endl;

            std::cerr
                << "Left: "
                << imgLeft.cols
                << " x "
                << imgLeft.rows
                << std::endl;

            std::cerr
                << "Right: "
                << imgRight.cols
                << " x "
                << imgRight.rows
                << std::endl;

            continue;
        }

        // ----------------------------------------------------
        // 4.4 保存校正后的左右图
        // ----------------------------------------------------

        cv::Mat rectifiedStereo;

        {
            const auto start = Clock::now();

            cv::imwrite(
                resPath + "/" +
                stem + "_left_rectified.png",
                imgLeft);

            cv::imwrite(
                resPath + "/" +
                stem + "_right_rectified.png",
                imgRight);

            cv::hconcat(
                imgLeft,
                imgRight,
                rectifiedStereo);

            cv::imwrite(
                resPath + "/" +
                stem + "_rectified_merged.png",
                rectifiedStereo);

            const auto end = Clock::now();

            rectifiedSaveMs = elapsedMs(start, end);
        }

        std::cout
            << "[TIME] 4. Rectified image saving: "
            << rectifiedSaveMs
            << " ms"
            << std::endl;

        // ----------------------------------------------------
        // 4.5 生成并保存带水平线的校正检查图
        // ----------------------------------------------------

        cv::Mat rectifiedWithLines;

        {
            const auto start = Clock::now();

            try
            {
                stereo::drawHorizontalLine(
                    rectifiedStereo,
                    rectifiedWithLines);
            }
            catch (const std::exception& e)
            {
                std::cerr
                    << "Horizontal-line drawing error: "
                    << e.what()
                    << std::endl;
            }

            if (!rectifiedWithLines.empty())
            {
                cv::imwrite(
                    resPath + "/" +
                    stem +
                    "_rectified_merged_with_lines.png",
                    rectifiedWithLines);
            }

            const auto end = Clock::now();

            epipolarCheckMs = elapsedMs(start, end);
        }

        std::cout
            << "[TIME] 5. Epipolar check image generation: "
            << epipolarCheckMs
            << " ms"
            << std::endl;

        // ----------------------------------------------------
        // 4.6 ONNX视差推理
        // ----------------------------------------------------

        std::cout
            << "Running stereo inference..."
            << std::endl;

        cv::Mat disp;

        try
        {
            const auto start = Clock::now();

            igev.compute(
                imgLeft,
                imgRight,
                disp);

            const auto end = Clock::now();

            inferenceMs = elapsedMs(start, end);
        }
        catch (const std::exception& e)
        {
            std::cerr
                << "Inference error: "
                << e.what()
                << std::endl;

            continue;
        }

        std::cout
            << "[TIME] 6. ONNX stereo inference: "
            << inferenceMs
            << " ms"
            << std::endl;

        if (disp.empty())
        {
            std::cerr
                << "Error: Disparity result is empty."
                << std::endl;

            continue;
        }

        // ----------------------------------------------------
        // 4.7 视差统计
        // ----------------------------------------------------

        {
            const auto start = Clock::now();

            printDisparityInfo(disp);

            const auto end = Clock::now();

            disparityStatisticsMs = elapsedMs(start, end);
        }

        std::cout
            << "[TIME] 7. Disparity statistics: "
            << disparityStatisticsMs
            << " ms"
            << std::endl;

        // ----------------------------------------------------
        // 4.8 保存浮点视差
        // ----------------------------------------------------

        {
            const auto start = Clock::now();

            cv::imwrite(
                resPath + "/" +
                stem + "_disp.tiff",
                disp);

            const auto end = Clock::now();

            disparitySaveMs = elapsedMs(start, end);
        }

        std::cout
            << "[TIME] 8. Floating-point disparity saving: "
            << disparitySaveMs
            << " ms"
            << std::endl;

        // ----------------------------------------------------
        // 4.9 生成并保存伪彩色视差图
        // ----------------------------------------------------

        cv::Mat colorDisp;

        {
            const auto start = Clock::now();

            try
            {
                stereo::createColorDisparityJET(
                    disp,
                    colorDisp);
            }
            catch (const std::exception& e)
            {
                std::cerr
                    << "Color disparity error: "
                    << e.what()
                    << std::endl;
            }

            if (!colorDisp.empty())
            {
                cv::imwrite(
                    resPath + "/" +
                    stem + "_color_disp.png",
                    colorDisp);
            }

            const auto end = Clock::now();

            colorDisparityMs = elapsedMs(start, end);
        }

        std::cout
            << "[TIME] 9. Color disparity generation and saving: "
            << colorDisparityMs
            << " ms"
            << std::endl;

        // ----------------------------------------------------
        // 4.10 三维重投影
        // ----------------------------------------------------

        cv::Mat xyz;

        if (!spa.Q.empty())
        {
            try
            {
                const auto start = Clock::now();

                stereo::reprojectTo3D(
                    disp,
                    spa.Q,
                    xyz);

                const auto end = Clock::now();

                reprojectionMs = elapsedMs(start, end);
            }
            catch (const std::exception& e)
            {
                std::cerr
                    << "3D reprojection error: "
                    << e.what()
                    << std::endl;
            }
        }

        std::cout
            << "[TIME] 10. 3D reprojection: "
            << reprojectionMs
            << " ms"
            << std::endl;

        // ----------------------------------------------------
        // 4.11 保存PCD点云
        // ----------------------------------------------------

        if (!xyz.empty())
        {
            try
            {
                const auto start = Clock::now();

                /*
                 * 视差以校正后的左图为参考，
                 * 点云颜色使用校正后的左图。
                 */
                stereo::writePointCloud(
                    imgLeft,
                    xyz,
                    resPath + "/" +
                    stem + ".pcd");

                const auto end = Clock::now();

                pointCloudSaveMs = elapsedMs(start, end);

                std::cout
                    << "Point cloud saved."
                    << std::endl;
            }
            catch (const std::exception& e)
            {
                std::cerr
                    << "Point cloud writing error: "
                    << e.what()
                    << std::endl;
            }
        }

        std::cout
            << "[TIME] 11. Point cloud saving: "
            << pointCloudSaveMs
            << " ms"
            << std::endl;

        // ----------------------------------------------------
        // 4.12 本张图片总耗时
        // ----------------------------------------------------

        const auto imageProcessEnd = Clock::now();

        const double imageTotalMs =
            elapsedMs(imageProcessStart, imageProcessEnd);

        const double measuredSubtotalMs =
            imageReadMs +
            rawSaveMs +
            rectificationMs +
            rectifiedSaveMs +
            epipolarCheckMs +
            inferenceMs +
            disparityStatisticsMs +
            disparitySaveMs +
            colorDisparityMs +
            reprojectionMs +
            pointCloudSaveMs;

        std::cout
            << "\n----------- Timing Summary -----------"
            << std::endl;

        std::cout
            << "Image reading:                  "
            << imageReadMs
            << " ms"
            << std::endl;

        std::cout
            << "Raw image saving:               "
            << rawSaveMs
            << " ms"
            << std::endl;

        std::cout
            << "Epipolar rectification:         "
            << rectificationMs
            << " ms"
            << std::endl;

        std::cout
            << "Rectified image saving:         "
            << rectifiedSaveMs
            << " ms"
            << std::endl;

        std::cout
            << "Epipolar check image:           "
            << epipolarCheckMs
            << " ms"
            << std::endl;

        std::cout
            << "ONNX inference:                 "
            << inferenceMs
            << " ms"
            << std::endl;

        std::cout
            << "Disparity statistics:           "
            << disparityStatisticsMs
            << " ms"
            << std::endl;

        std::cout
            << "Floating disparity saving:      "
            << disparitySaveMs
            << " ms"
            << std::endl;

        std::cout
            << "Color disparity processing:     "
            << colorDisparityMs
            << " ms"
            << std::endl;

        std::cout
            << "3D reprojection:                "
            << reprojectionMs
            << " ms"
            << std::endl;

        std::cout
            << "Point cloud saving:             "
            << pointCloudSaveMs
            << " ms"
            << std::endl;

        std::cout
            << "Measured step subtotal:         "
            << measuredSubtotalMs
            << " ms"
            << std::endl;

        std::cout
            << "Complete image processing time: "
            << imageTotalMs
            << " ms"
            << std::endl;

        if (imageTotalMs > 0.0)
        {
            std::cout
                << "Equivalent processing FPS:      "
                << 1000.0 / imageTotalMs
                << " FPS"
                << std::endl;
        }

        std::cout
            << "--------------------------------------"
            << std::endl;

        // ----------------------------------------------------
        // 4.13 累加统计
        // ----------------------------------------------------

        totalImageReadMs += imageReadMs;
        totalRawSaveMs += rawSaveMs;
        totalRectificationMs += rectificationMs;
        totalRectifiedSaveMs += rectifiedSaveMs;
        totalEpipolarCheckMs += epipolarCheckMs;
        totalInferenceMs += inferenceMs;
        totalDisparityStatisticsMs += disparityStatisticsMs;
        totalDisparitySaveMs += disparitySaveMs;
        totalColorDisparityMs += colorDisparityMs;
        totalReprojectionMs += reprojectionMs;
        totalPointCloudSaveMs += pointCloudSaveMs;
        totalPerImageMs += imageTotalMs;

        successCount++;

        std::cout
            << "Success: "
            << stem
            << std::endl;
    }

    // ========================================================
    // 5. 全部图像平均耗时
    // ========================================================

    std::cout
        << "\n========================================"
        << std::endl;

    std::cout
        << "All tasks finished."
        << std::endl;

    std::cout
        << "Successfully processed: "
        << successCount
        << " / "
        << imageFiles.size()
        << std::endl;

    if (successCount > 0)
    {
        const double count =
            static_cast<double>(successCount);

        const double averageImageReadMs =
            totalImageReadMs / count;

        const double averageRawSaveMs =
            totalRawSaveMs / count;

        const double averageRectificationMs =
            totalRectificationMs / count;

        const double averageRectifiedSaveMs =
            totalRectifiedSaveMs / count;

        const double averageEpipolarCheckMs =
            totalEpipolarCheckMs / count;

        const double averageInferenceMs =
            totalInferenceMs / count;

        const double averageDisparityStatisticsMs =
            totalDisparityStatisticsMs / count;

        const double averageDisparitySaveMs =
            totalDisparitySaveMs / count;

        const double averageColorDisparityMs =
            totalColorDisparityMs / count;

        const double averageReprojectionMs =
            totalReprojectionMs / count;

        const double averagePointCloudSaveMs =
            totalPointCloudSaveMs / count;

        const double averageImageTotalMs =
            totalPerImageMs / count;

        const double averageMeasuredSubtotalMs =
            averageImageReadMs +
            averageRawSaveMs +
            averageRectificationMs +
            averageRectifiedSaveMs +
            averageEpipolarCheckMs +
            averageInferenceMs +
            averageDisparityStatisticsMs +
            averageDisparitySaveMs +
            averageColorDisparityMs +
            averageReprojectionMs +
            averagePointCloudSaveMs;

        std::cout
            << "\n========== Average Timing =========="
            << std::endl;

        std::cout
            << "Average image reading:                  "
            << averageImageReadMs
            << " ms"
            << std::endl;

        std::cout
            << "Average raw image saving:               "
            << averageRawSaveMs
            << " ms"
            << std::endl;

        std::cout
            << "Average epipolar rectification:         "
            << averageRectificationMs
            << " ms"
            << std::endl;

        std::cout
            << "Average rectified image saving:         "
            << averageRectifiedSaveMs
            << " ms"
            << std::endl;

        std::cout
            << "Average epipolar check image:           "
            << averageEpipolarCheckMs
            << " ms"
            << std::endl;

        std::cout
            << "Average ONNX inference:                 "
            << averageInferenceMs
            << " ms"
            << std::endl;

        std::cout
            << "Average disparity statistics:           "
            << averageDisparityStatisticsMs
            << " ms"
            << std::endl;

        std::cout
            << "Average floating disparity saving:      "
            << averageDisparitySaveMs
            << " ms"
            << std::endl;

        std::cout
            << "Average color disparity processing:     "
            << averageColorDisparityMs
            << " ms"
            << std::endl;

        std::cout
            << "Average 3D reprojection:                "
            << averageReprojectionMs
            << " ms"
            << std::endl;

        std::cout
            << "Average point cloud saving:             "
            << averagePointCloudSaveMs
            << " ms"
            << std::endl;

        std::cout
            << "Average measured step subtotal:         "
            << averageMeasuredSubtotalMs
            << " ms"
            << std::endl;

        std::cout
            << "Average complete image processing time: "
            << averageImageTotalMs
            << " ms"
            << std::endl;

        if (averageImageTotalMs > 0.0)
        {
            std::cout
                << "Average equivalent FPS:                 "
                << 1000.0 / averageImageTotalMs
                << " FPS"
                << std::endl;
        }

        if (averageMeasuredSubtotalMs > 0.0)
        {
            std::cout
                << "Inference proportion:                   "
                << 100.0 *
                averageInferenceMs /
                averageMeasuredSubtotalMs
                << " %"
                << std::endl;
        }

        std::cout
            << "===================================="
            << std::endl;
    }

    // ========================================================
    // 6. 整个程序总耗时
    // ========================================================

    const auto programEnd = Clock::now();

    const double programTotalMs =
        elapsedMs(programStart, programEnd);

    std::cout
        << "\nTotal program running time: "
        << programTotalMs
        << " ms"
        << std::endl;

    std::cout
        << "Total program running time: "
        << programTotalMs / 1000.0
        << " s"
        << std::endl;

    return 0;
}

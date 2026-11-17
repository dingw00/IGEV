#pragma once

#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

// 兼容两种导出器输入命名，并返回左图、右图在模型输入列表中的位置。
inline std::array<size_t, 2> stereoInputIndices(const std::vector<std::string>& names) {
    if (names.size() != 2) throw std::runtime_error("Stereo model must have exactly two inputs");
    for (const auto& pair : {std::array<std::string, 2>{"leftImage", "rightImage"},
                             std::array<std::string, 2>{"image1", "image2"}}) {
        for (size_t left = 0; left < names.size(); ++left) {
            if (names[left] == pair[0] && names[1 - left] == pair[1]) return {left, 1 - left};
        }
    }
    throw std::runtime_error("Unsupported stereo model input names");
}

// 允许模型用 -1 表示动态维度，其余维度必须与调用方预期完全一致。
inline bool stereoShapeMatches(const std::vector<int64_t>& actual,
                               const std::vector<int64_t>& expected) {
    if (actual.size() != expected.size()) return false;
    for (size_t index = 0; index < actual.size(); ++index) {
        if (actual[index] != -1 && actual[index] != expected[index]) return false;
    }
    return true;
}
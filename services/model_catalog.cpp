/**
 * @file model_catalog.cpp
 * @brief 扫描 models 目录，配对 onnx/names，供 flag0/flag2 / GET /models 使用。
 */

#include "model_catalog.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>

#include "../utils/logger/vp_logger.h"

namespace vp_services {
namespace fs = std::filesystem;

namespace {

std::string to_lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

std::string stem_of(const fs::path& p) {
    return p.stem().string();
}

std::string strip_trailing_digits(std::string s) {
    while (!s.empty() && std::isdigit(static_cast<unsigned char>(s.back()))) {
        s.pop_back();
    }
    return s;
}

}  // namespace

ModelCatalog& ModelCatalog::instance() {
    static ModelCatalog cat;
    return cat;
}

ModelCatalog::ModelCatalog() {
    if (const char* env = std::getenv("VP_MODELS_DIR")) {
        if (env[0]) models_dir_ = env;
    }
    refresh();
}

void ModelCatalog::set_models_dir(const std::string& dir) {
    std::lock_guard<std::mutex> lock(mutex_);
    models_dir_ = dir.empty() ? "./models" : dir;
    refresh();
}

const std::string& ModelCatalog::models_dir() const {
    return models_dir_;
}

std::vector<std::string> ModelCatalog::load_names_file(const std::string& path) {
    std::vector<std::string> names;
    if (path.empty()) return names;
    std::ifstream in(path);
    if (!in) return names;
    std::string line;
    while (std::getline(in, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
        // 去 UTF-8 BOM
        if (names.empty() && line.size() >= 3 &&
            static_cast<unsigned char>(line[0]) == 0xEF &&
            static_cast<unsigned char>(line[1]) == 0xBB &&
            static_cast<unsigned char>(line[2]) == 0xBF) {
            line = line.substr(3);
        }
        if (!line.empty()) names.push_back(line);
    }
    return names;
}

std::string ModelCatalog::find_names_for_onnx(const std::string& onnx_path) const {
    const fs::path onnx(onnx_path);
    const fs::path dir = onnx.parent_path().empty() ? fs::path(models_dir_) : onnx.parent_path();
    const std::string stem = stem_of(onnx);

    const fs::path exact = dir / (stem + ".names");
    if (fs::exists(exact)) return exact.string();

    // cheliangshigu1.onnx → cheliangshigu.names
    const std::string base = strip_trailing_digits(stem);
    if (!base.empty() && base != stem) {
        const fs::path alt = dir / (base + ".names");
        if (fs::exists(alt)) return alt.string();
    }
    return {};
}

void ModelCatalog::refresh() {
    // 无内部加锁：构造期单线程调用；set_models_dir 已持 mutex_。
    // 若外部单独调 refresh，请自行与 list/resolve 串行。
    by_id_.clear();
    ordered_.clear();

    std::error_code ec;
    if (!fs::exists(models_dir_, ec)) {
        VP_WARN("[models] 目录不存在: " + models_dir_);
        return;
    }

    std::vector<fs::path> onnx_files;
    for (auto& ent : fs::directory_iterator(models_dir_, ec)) {
        if (!ent.is_regular_file()) continue;
        auto ext = to_lower(ent.path().extension().string());
        if (ext == ".onnx") onnx_files.push_back(ent.path());
    }
    std::sort(onnx_files.begin(), onnx_files.end());

    for (const auto& onnx : onnx_files) {
        ModelInfo info;
        info.id = stem_of(onnx);
        info.onnx_path = onnx.string();
        info.names_path = find_names_for_onnx(info.onnx_path);
        info.class_names = load_names_file(info.names_path);
        by_id_[to_lower(info.id)] = info;
        // 也登记去尾数字的别名（cheliangshigu → cheliangshigu1.onnx）
        const std::string alias = strip_trailing_digits(info.id);
        if (!alias.empty() && to_lower(alias) != to_lower(info.id) &&
            by_id_.find(to_lower(alias)) == by_id_.end()) {
            by_id_[to_lower(alias)] = info;
        }
        ordered_.push_back(info);
        VP_INFO("[models] " + info.id + " classes=" + std::to_string(info.class_names.size()) +
                (info.names_path.empty() ? " (无 names)" : " names=" + info.names_path));
    }
}

std::vector<ModelInfo> ModelCatalog::list() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return ordered_;
}

ModelInfo ModelCatalog::resolve(const std::string& key_or_path) const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (key_or_path.empty()) {
        throw std::runtime_error("模型名为空");
    }

    // 绝对/相对路径直接指向 onnx
    fs::path as_path(key_or_path);
    std::error_code ec;
    if (as_path.extension() == ".onnx" || fs::exists(as_path, ec)) {
        fs::path onnx = as_path;
        if (onnx.extension() != ".onnx") {
            // 可能是无后缀的相对路径
            if (fs::exists(fs::path(models_dir_) / (key_or_path + ".onnx"), ec)) {
                onnx = fs::path(models_dir_) / (key_or_path + ".onnx");
            }
        } else if (!onnx.is_absolute() && !fs::exists(onnx, ec)) {
            const fs::path under = fs::path(models_dir_) / onnx.filename();
            if (fs::exists(under, ec)) onnx = under;
        }
        if (!fs::exists(onnx, ec)) {
            throw std::runtime_error("找不到模型文件: " + key_or_path);
        }
        ModelInfo info;
        info.id = stem_of(onnx);
        info.onnx_path = onnx.string();
        info.names_path = find_names_for_onnx(info.onnx_path);
        info.class_names = load_names_file(info.names_path);
        return info;
    }

    // 纯 id：aqm / bus / models_vehicle
    std::string key = key_or_path;
    if (key.size() > 5 && to_lower(key.substr(key.size() - 5)) == ".onnx") {
        key = key.substr(0, key.size() - 5);
    }
    auto it = by_id_.find(to_lower(key));
    if (it != by_id_.end()) return it->second;

    // 再试 models_dir/id.onnx
    const fs::path guess = fs::path(models_dir_) / (key + ".onnx");
    if (fs::exists(guess, ec)) {
        ModelInfo info;
        info.id = key;
        info.onnx_path = guess.string();
        info.names_path = find_names_for_onnx(info.onnx_path);
        info.class_names = load_names_file(info.names_path);
        return info;
    }

    throw std::runtime_error("未知模型: " + key_or_path + "（可用 GET /models 查看）");
}

}

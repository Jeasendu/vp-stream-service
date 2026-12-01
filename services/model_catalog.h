#pragma once

/**
 * @file model_catalog.h
 * @brief 模型目录：扫描 models/*.onnx，配对 *.names（UTF-8 中文一类一行）。
 *
 * resolve() 接受：目录 id、文件名、相对/绝对 onnx 路径。
 */

#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace vp_services {

    struct ModelInfo {
        std::string id;          ///< 如 aqm / bus（一般等于 onnx stem）
        std::string onnx_path;
        std::string names_path;
        std::vector<std::string> class_names;  ///< 与 class_id 顺序对应
    };

    class ModelCatalog {
    public:
        static ModelCatalog& instance();

        void set_models_dir(const std::string& dir);
        const std::string& models_dir() const;

        /** 重新扫描目录；启动时与 set_models_dir 时调用 */
        void refresh();
        std::vector<ModelInfo> list() const;

        /**
         * 解析模型键。
         * @throws std::runtime_error 找不到 onnx 时
         */
        ModelInfo resolve(const std::string& key_or_path) const;

        static std::vector<std::string> load_names_file(const std::string& path);

    private:
        ModelCatalog();
        /** 优先同名 .names，其次去掉尾部数字再匹配 */
        std::string find_names_for_onnx(const std::string& onnx_path) const;

        mutable std::mutex mutex_;
        std::string models_dir_ = "./models";
        std::unordered_map<std::string, ModelInfo> by_id_;
        std::vector<ModelInfo> ordered_;
    };

}

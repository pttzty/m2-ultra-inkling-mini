#pragma once
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace inkling {

struct TensorInfo {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t data_offset_start = 0;
    uint64_t data_offset_end = 0;
    uint64_t nbytes() const { return data_offset_end - data_offset_start; }
};

class SafeTensorsFile {
public:
    SafeTensorsFile() = default;
    ~SafeTensorsFile() { close_file(); }

    SafeTensorsFile(const SafeTensorsFile&) = delete;
    SafeTensorsFile& operator=(const SafeTensorsFile&) = delete;

    void open(const std::string& path) {
        close_file();
        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) {
            throw std::runtime_error("Failed to open safetensors: " + path);
        }
        struct stat st{};
        if (fstat(fd_, &st) != 0) {
            close_file();
            throw std::runtime_error("Failed to stat safetensors: " + path);
        }
        file_size_ = static_cast<size_t>(st.st_size);
        mapped_ = mmap(nullptr, file_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
        if (mapped_ == MAP_FAILED) {
            mapped_ = nullptr;
            close_file();
            throw std::runtime_error("Failed to mmap safetensors: " + path);
        }
        madvise(mapped_, file_size_, MADV_SEQUENTIAL);

        if (file_size_ < 8) {
            throw std::runtime_error("Safetensors file too small: " + path);
        }
        uint64_t hdr_len = 0;
        std::memcpy(&hdr_len, mapped_, 8);
        if (8 + hdr_len > file_size_) {
            throw std::runtime_error("Invalid safetensors header length");
        }
        data_base_ = static_cast<const uint8_t*>(mapped_) + 8 + hdr_len;
        std::string hdr(static_cast<const char*>(mapped_) + 8, hdr_len);
        parse_header(hdr);
    }

    void close_file() {
        if (mapped_) {
            munmap(mapped_, file_size_);
            mapped_ = nullptr;
        }
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
        file_size_ = 0;
        data_base_ = nullptr;
        tensors_.clear();
    }

    bool has(const std::string& name) const {
        return tensors_.find(name) != tensors_.end();
    }

    const TensorInfo& info(const std::string& name) const {
        auto it = tensors_.find(name);
        if (it == tensors_.end()) {
            throw std::runtime_error("Missing tensor in safetensors: " + name);
        }
        return it->second;
    }

    const uint8_t* ptr(const std::string& name) const {
        const auto& ti = info(name);
        return data_base_ + ti.data_offset_start;
    }

    const std::unordered_map<std::string, TensorInfo>& tensors() const { return tensors_; }

private:
    int fd_ = -1;
    void* mapped_ = nullptr;
    size_t file_size_ = 0;
    const uint8_t* data_base_ = nullptr;
    std::unordered_map<std::string, TensorInfo> tensors_;

    static void skip_ws(const std::string& s, size_t& i) {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i;
    }

    static std::string parse_str(const std::string& s, size_t& i) {
        skip_ws(s, i);
        if (i >= s.size() || s[i] != '"') throw std::runtime_error("JSON expected '\"'");
        ++i;
        std::string out;
        while (i < s.size() && s[i] != '"') {
            if (s[i] == '\\' && i + 1 < s.size()) {
                ++i;
                out.push_back(s[i++]);
            } else {
                out.push_back(s[i++]);
            }
        }
        if (i >= s.size() || s[i] != '"') throw std::runtime_error("JSON unterminated string");
        ++i;
        return out;
    }

    static uint64_t parse_uint(const std::string& s, size_t& i) {
        skip_ws(s, i);
        uint64_t v = 0;
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') {
            v = v * 10 + (s[i++] - '0');
        }
        return v;
    }

    static void skip_value(const std::string& s, size_t& i) {
        skip_ws(s, i);
        if (i >= s.size()) return;
        if (s[i] == '"') {
            (void)parse_str(s, i);
        } else if (s[i] == '{') {
            int depth = 0;
            while (i < s.size()) {
                if (s[i] == '"') { (void)parse_str(s, i); continue; }
                if (s[i] == '{') ++depth;
                else if (s[i] == '}') { if (--depth == 0) { ++i; break; } }
                ++i;
            }
        } else if (s[i] == '[') {
            int depth = 0;
            while (i < s.size()) {
                if (s[i] == '"') { (void)parse_str(s, i); continue; }
                if (s[i] == '[') ++depth;
                else if (s[i] == ']') { if (--depth == 0) { ++i; break; } }
                ++i;
            }
        } else {
            while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']') ++i;
        }
    }

    void parse_header(const std::string& s) {
        size_t i = 0;
        skip_ws(s, i);
        if (i >= s.size() || s[i] != '{') throw std::runtime_error("Safetensors header not JSON object");
        ++i;
        while (i < s.size()) {
            skip_ws(s, i);
            if (i < s.size() && s[i] == '}') break;
            std::string key = parse_str(s, i);
            skip_ws(s, i);
            if (s[i] != ':') throw std::runtime_error("Expected ':'");
            ++i;
            if (key == "__metadata__") {
                skip_value(s, i);
            } else {
                skip_ws(s, i);
                if (s[i] != '{') throw std::runtime_error("Expected tensor object");
                ++i;
                TensorInfo ti;
                while (i < s.size()) {
                    skip_ws(s, i);
                    if (s[i] == '}') { ++i; break; }
                    std::string f = parse_str(s, i);
                    skip_ws(s, i);
                    if (s[i] != ':') throw std::runtime_error("Expected ':' in tensor");
                    ++i;
                    if (f == "dtype") {
                        ti.dtype = parse_str(s, i);
                    } else if (f == "shape") {
                        skip_ws(s, i);
                        if (s[i] != '[') throw std::runtime_error("Expected '[' for shape");
                        ++i;
                        while (i < s.size()) {
                            skip_ws(s, i);
                            if (s[i] == ']') { ++i; break; }
                            ti.shape.push_back(static_cast<int64_t>(parse_uint(s, i)));
                            skip_ws(s, i);
                            if (i < s.size() && s[i] == ',') ++i;
                        }
                    } else if (f == "data_offsets") {
                        skip_ws(s, i);
                        if (s[i] != '[') throw std::runtime_error("Expected '[' for offsets");
                        ++i;
                        ti.data_offset_start = parse_uint(s, i);
                        skip_ws(s, i);
                        if (s[i] == ',') ++i;
                        ti.data_offset_end = parse_uint(s, i);
                        skip_ws(s, i);
                        if (s[i] == ']') ++i;
                    } else {
                        skip_value(s, i);
                    }
                    skip_ws(s, i);
                    if (i < s.size() && s[i] == ',') ++i;
                }
                tensors_.emplace(std::move(key), std::move(ti));
            }
            skip_ws(s, i);
            if (i < s.size() && s[i] == ',') ++i;
        }
    }
};

} // namespace inkling

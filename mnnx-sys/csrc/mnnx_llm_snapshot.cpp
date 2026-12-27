#define MNN_SUPPORT_TRANSFORMER_FUSE 1

#include "mnnx_llm_internal.hpp"

#include <llm/llm.hpp>
#include <llmconfig.hpp>
#include <core/Backend.hpp>
#include <core/KVMeta.hpp>
#include <core/MNNFileUtils.h>
#include <core/Session.hpp>
#include <module/StaticModule.hpp>
#include <backend/cpu/CPUAttention.hpp>
#include <backend/cpu/CPULinearAttention.hpp>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

/*
 * MNN keeps the KV cache manager and prefix-cache bookkeeping private.
 * Explicit instantiation reaches those members without changing MNN; every
 * pointer and type below is MNN-owned and version-matched to the vendored
 * engine.
 */
template <typename Tag, typename Tag::type M>
struct MemberAccess {
    friend typename Tag::type get(Tag) { return M; }
};

struct LlmModuleTag {
    using type = std::shared_ptr<MNN::Express::Module> MNN::Transformer::Llm::*;
    friend type get(LlmModuleTag);
};
template struct MemberAccess<LlmModuleTag, &MNN::Transformer::Llm::mModule>;

struct LlmMetaTag {
    using type = std::shared_ptr<MNN::KVMeta> MNN::Transformer::Llm::*;
    friend type get(LlmMetaTag);
};
template struct MemberAccess<LlmMetaTag, &MNN::Transformer::Llm::mMeta>;

struct LlmPrefixModeTag {
    using type = bool MNN::Transformer::Llm::*;
    friend type get(LlmPrefixModeTag);
};
template struct MemberAccess<LlmPrefixModeTag,
                             &MNN::Transformer::Llm::mPrefixCacheMode>;

struct LlmPrefixFileNameTag {
    using type = std::string MNN::Transformer::Llm::*;
    friend type get(LlmPrefixFileNameTag);
};
template struct MemberAccess<LlmPrefixFileNameTag,
                             &MNN::Transformer::Llm::mPrefixCacheFileName>;

struct LlmCallIndexTag {
    using type = int MNN::Transformer::Llm::*;
    friend type get(LlmCallIndexTag);
};
template struct MemberAccess<LlmCallIndexTag, &MNN::Transformer::Llm::mCallIndex>;

struct LlmPrefixLengthTag {
    using type = int MNN::Transformer::Llm::*;
    friend type get(LlmPrefixLengthTag);
};
template struct MemberAccess<LlmPrefixLengthTag,
                             &MNN::Transformer::Llm::mPrefixLength>;

struct LlmPrefixFileExistTag {
    using type = bool MNN::Transformer::Llm::*;
    friend type get(LlmPrefixFileExistTag);
};
template struct MemberAccess<LlmPrefixFileExistTag,
                             &MNN::Transformer::Llm::mIsPrefixFileExist>;

struct LlmPrefixCountTag {
    using type = int MNN::Transformer::Llm::*;
    friend type get(LlmPrefixCountTag);
};
template struct MemberAccess<LlmPrefixCountTag,
                             &MNN::Transformer::Llm::mPrefixCacheNums>;

struct LlmPendingEraseTag {
    using type = size_t MNN::Transformer::Llm::*;
    friend type get(LlmPendingEraseTag);
};
template struct MemberAccess<LlmPendingEraseTag,
                             &MNN::Transformer::Llm::mPendingEraseEnd>;

struct LlmCachedPromptTextTag {
    using type = std::string MNN::Transformer::Llm::*;
    friend type get(LlmCachedPromptTextTag);
};
template struct MemberAccess<LlmCachedPromptTextTag,
                             &MNN::Transformer::Llm::mCachedPromptText>;

struct LlmInspectLayoutTag {
    using type = bool (MNN::Transformer::Llm::*)();
    friend type get(LlmInspectLayoutTag);
};
template struct MemberAccess<LlmInspectLayoutTag,
                             &MNN::Transformer::Llm::inspectCacheLayout>;

struct LlmHasLinearTag {
    using type = bool MNN::Transformer::Llm::*;
    friend type get(LlmHasLinearTag);
};
template struct MemberAccess<LlmHasLinearTag,
                             &MNN::Transformer::Llm::mHasLinearAttention>;

struct LlmHasSparseTag {
    using type = bool MNN::Transformer::Llm::*;
    friend type get(LlmHasSparseTag);
};
template struct MemberAccess<LlmHasSparseTag,
                             &MNN::Transformer::Llm::mHasSparseCache>;

struct LlmPrefixNeedsValueTag {
    using type = std::vector<bool> MNN::Transformer::Llm::*;
    friend type get(LlmPrefixNeedsValueTag);
};
template struct MemberAccess<LlmPrefixNeedsValueTag,
                             &MNN::Transformer::Llm::mPrefixNeedsValue>;

struct AttentionManagerTag {
    using type = std::shared_ptr<MNN::CPUKVCacheManager> MNN::CPUAttention::*;
    friend type get(AttentionManagerTag);
};
template struct MemberAccess<AttentionManagerTag,
                             &MNN::CPUAttention::mKVCacheManager>;

struct LinearStateTag {
    using type = std::shared_ptr<MNN::StateCache> MNN::CPULinearAttention::*;
    friend type get(LinearStateTag);
};
template struct MemberAccess<LinearStateTag,
                             &MNN::CPULinearAttention::mStateCache>;

struct LinearPrefixDirTag {
    using type = std::string MNN::CPULinearAttention::*;
    friend type get(LinearPrefixDirTag);
};
template struct MemberAccess<LinearPrefixDirTag,
                             &MNN::CPULinearAttention::mPrefixCacheDir>;

#define MNNX_CACHE_MEMBER(Tag, Class, Field, Type)                         \
    struct Tag {                                                           \
        using type = Type Class::*;                                        \
        friend type get(Tag);                                              \
    };                                                                     \
    template struct MemberAccess<Tag, &Class::Field>;

MNNX_CACHE_MEMBER(KeyFdTag, MNN::KVCacheManager, mKeyCacheFD, file_t)
MNNX_CACHE_MEMBER(ValueFdTag, MNN::KVCacheManager, mValueCacheFD, file_t)
MNNX_CACHE_MEMBER(MapKeyTag, MNN::KVCacheManager, mMapKeyAddr, int8_t*)
MNNX_CACHE_MEMBER(MapValueTag, MNN::KVCacheManager, mMapValueAddr, int8_t*)
MNNX_CACHE_MEMBER(KvInDiskTag, MNN::KVCacheManager, mKVCacheInDisk, bool)
MNNX_CACHE_MEMBER(SaveShareTag, MNN::KVCacheManager, mSaveShareKvPrefix, bool)
MNNX_CACHE_MEMBER(PastLengthTag, MNN::KVCacheManager, mPastLength, int)
MNNX_CACHE_MEMBER(MaxLengthTag, MNN::KVCacheManager, mMaxLength, int)
MNNX_CACHE_MEMBER(BytesTag, MNN::KVCacheManager, mBytes, int)
MNNX_CACHE_MEMBER(KvHeadsTag, MNN::KVCacheManager, mKvNumHead, int)
MNNX_CACHE_MEMBER(HeadDimTag, MNN::KVCacheManager, mHeadDim, int)
MNNX_CACHE_MEMBER(ManagerMetaTag, MNN::KVCacheManager, mMeta, MNN::KVMeta*)
MNNX_CACHE_MEMBER(KeyPathTag, MNN::KVCacheManager, mKeyCachePath, std::string)
MNNX_CACHE_MEMBER(ValuePathTag, MNN::KVCacheManager, mValueCachePath,
                  std::string)
MNNX_CACHE_MEMBER(PastKeyTag, MNN::KVCacheManager, mPastKey,
                  std::shared_ptr<MNN::Tensor>)
MNNX_CACHE_MEMBER(PastValueTag, MNN::KVCacheManager, mPastValue,
                  std::shared_ptr<MNN::Tensor>)
MNNX_CACHE_MEMBER(PackLTag, MNN::CPUKVCacheManager, lP, int)
MNNX_CACHE_MEMBER(PackHPackTag, MNN::CPUKVCacheManager, hP, int)
MNNX_CACHE_MEMBER(KeyPerHeadTag, MNN::CPUKVCacheManager,
                  mCurrentKeySizePerHead, size_t)
MNNX_CACHE_MEMBER(ValuePerHeadTag, MNN::CPUKVCacheManager,
                  mCurrentValueSizePerHead, size_t)
MNNX_CACHE_MEMBER(KeyQuantTag, MNN::CPUKVCacheManager, mKeyQuantMode,
                  MNN::AttentionConfig::Quant)
MNNX_CACHE_MEMBER(ValueQuantTag, MNN::CPUKVCacheManager, mValueQuantMode,
                  MNN::AttentionConfig::Quant)
MNNX_CACHE_MEMBER(FlashUpperKvTag, MNN::CPUKVCacheManager,
                  mFlashAttentionUpperKv, size_t)
MNNX_CACHE_MEMBER(UseFlashTag, MNN::CPUKVCacheManager, mUseFlashAttention, bool)

struct FlashChunkKvTag {
    using type = size_t (MNN::CPUKVCacheManager::*)() const;
    friend type get(FlashChunkKvTag);
};
template struct MemberAccess<FlashChunkKvTag,
                             &MNN::CPUKVCacheManager::flashAttentionChunkKv>;

enum class LayerKind { Attention, Linear };

struct PrefixLayout {
    bool has_linear_attention = false;
    std::vector<bool> needs_value;
};

struct SnapshotLayer {
    LayerKind kind = LayerKind::Attention;
    bool needs_value = false;
    MNN::CPUKVCacheManager* attention = nullptr;
    MNN::StateCache* linear = nullptr;
    std::string prefix_dir;
};

enum class CollectStatus { Ok, Unsupported, Uninitialized };

struct LayerMeta {
    uint64_t tokens = 0;
    LayerKind kind = LayerKind::Attention;
    int heads = 0;
    int head_dim = 0;
    int bytes = 0;
    int lP = 0;
    int hP = 0;
    uint64_t upper = 0;
    bool use_flash = false;
    uint64_t conv_bytes = 0;
    uint64_t recurrent_bytes = 0;
};

bool inspect_layout(MNN::Transformer::Llm* engine, PrefixLayout& out) {
    if (!(engine->*get(LlmInspectLayoutTag{}))()) {
        return false;
    }
    if (engine->*get(LlmHasSparseTag{})) {
        return false;
    }
    const int nums = (engine->*get(LlmPrefixCountTag{}));
    const auto& needs_value = (engine->*get(LlmPrefixNeedsValueTag{}));
    if (nums <= 0 || needs_value.size() != static_cast<size_t>(nums)) {
        return false;
    }
    out.has_linear_attention = (engine->*get(LlmHasLinearTag{}));
    out.needs_value.assign(needs_value.begin(), needs_value.end());
    return true;
}

void reset_prefix_fields(MNN::Transformer::Llm* engine) {
    (engine->*get(LlmPrefixModeTag{})) = false;
    (engine->*get(LlmPrefixFileNameTag{})).clear();
    (engine->*get(LlmCallIndexTag{})) = 0;
    (engine->*get(LlmPrefixLengthTag{})) = 0;
    (engine->*get(LlmPrefixFileExistTag{})) = false;
    (engine->*get(LlmPendingEraseTag{})) = 0;
    (engine->*get(LlmCachedPromptTextTag{})).clear();
}

bool collect_caches(
    const MNN::Express::Module* module,
    std::vector<const MNN::Schedule::OpCacheInfo*>& caches,
    std::vector<LayerKind>& kinds) {
    if (module == nullptr) {
        return true;
    }
    if (module->type() == "StaticModule") {
        const auto* static_module =
            static_cast<const MNN::Express::StaticModule*>(module);
        const MNN::Session* session = static_module->getSession();
        if (session == nullptr) {
            return false;
        }
        auto& pipeline =
            const_cast<MNN::Session*>(session)->getPipelineInfo(0).second;
        for (auto& op_cache : pipeline) {
            const MNN::Op* op = op_cache.op;
            if (op == nullptr) {
                continue;
            }
            if (op->type() == MNN::OpType_SparseAttentionIndexer) {
                continue;
            }
            if (op->type() == MNN::OpType_Attention) {
                const auto* param = op->main_as_AttentionParam();
                if (param == nullptr || !param->kv_cache()) {
                    continue;
                }
                if (param->has_token_indices()) {
                    return false;
                }
                // Shared layers reuse their owner's prefix file; MNN's
                // inspectAttentionLayout excludes them from mPrefixNeedsValue.
                if (param->kv_shared_layer_index() >= 0) {
                    continue;
                }
                caches.push_back(&op_cache);
                kinds.push_back(LayerKind::Attention);
            } else if (op->type() == MNN::OpType_LinearAttention) {
                const auto* param = op->main_as_LinearAttentionParam();
                if (param == nullptr || param->attn_type() == nullptr) {
                    return false;
                }
                const std::string type = param->attn_type()->str();
                if (type != "short_conv" && type != "gated_delta_rule") {
                    return false;
                }
                caches.push_back(&op_cache);
                kinds.push_back(LayerKind::Linear);
            }
        }
        return true;
    }
    for (const auto& child : module->getChildren()) {
        if (!collect_caches(child.get(), caches, kinds)) {
            return false;
        }
    }
    return true;
}

CollectStatus collect_layers(const MNN::Express::Module* module,
                             const PrefixLayout& layout,
                             std::vector<SnapshotLayer>& layers) {
    std::vector<const MNN::Schedule::OpCacheInfo*> caches;
    std::vector<LayerKind> kinds;
    if (!collect_caches(module, caches, kinds) ||
        caches.size() != layout.needs_value.size()) {
        return CollectStatus::Unsupported;
    }
    std::unordered_set<const MNN::Execution*> seen;
    for (size_t index = 0; index < caches.size(); ++index) {
        const auto* op_cache = caches[index];
        const MNN::Op* op = op_cache->op;
        MNN::Execution* execution = nullptr;
        for (const auto& cached : op_cache->executionCache) {
            MNN::Execution* candidate = cached.second.get();
            if (candidate != nullptr && candidate->backend() != nullptr &&
                (candidate->backend()->type() == MNN_FORWARD_CPU ||
                 candidate->backend()->type() == MNN_FORWARD_CPU_EXTENSION)) {
                execution = candidate;
                break;
            }
        }
        if (execution == nullptr || !seen.insert(execution).second) {
            return CollectStatus::Uninitialized;
        }
        SnapshotLayer layer;
        layer.kind = kinds[index];
        layer.needs_value = layout.needs_value[index];
        if (layer.kind == LayerKind::Attention) {
            auto* attention = static_cast<MNN::CPUAttention*>(execution);
            auto manager = (attention->*get(AttentionManagerTag{}));
            if (!manager) {
                return CollectStatus::Uninitialized;
            }
            if (!layer.needs_value) {
                return CollectStatus::Unsupported;
            }
            const auto* config = manager->config();
            if (config == nullptr) {
                return CollectStatus::Uninitialized;
            }
            layer.attention = manager.get();
            layer.prefix_dir = config->mPrefixCacheDir;
        } else {
            auto* linear = static_cast<MNN::CPULinearAttention*>(execution);
            auto state = (linear->*get(LinearStateTag{}));
            if (!state) {
                return CollectStatus::Uninitialized;
            }
            const auto* param = op->main_as_LinearAttentionParam();
            const std::string type =
                param != nullptr && param->attn_type() != nullptr
                    ? param->attn_type()->str()
                    : std::string();
            if ((type == "short_conv") == layer.needs_value) {
                return CollectStatus::Unsupported;
            }
            layer.linear = state.get();
            layer.prefix_dir = (linear->*get(LinearPrefixDirTag{}));
        }
        if (layer.prefix_dir.empty()) {
            return CollectStatus::Uninitialized;
        }
        layers.push_back(std::move(layer));
    }
    return CollectStatus::Ok;
}

bool require_shared_prefix_dir(const std::vector<SnapshotLayer>& layers,
                               std::string& out_dir) {
    out_dir = layers.front().prefix_dir;
    for (const auto& layer : layers) {
        if (layer.prefix_dir != out_dir) {
            return false;
        }
    }
    return true;
}

bool file_nonempty(const std::string& path) {
    file_t file = MNNOpenFile(path.c_str(), MNN_FILE_READ);
    if (file == INVALID_FILE) {
        return false;
    }
    const size_t size = MNNGetFileSize(file);
    MNNCloseFile(file);
    return size != INVALID_SIZE && size > 0;
}

bool write_bytes_file(const std::string& path, const int8_t* data,
                      size_t size) {
    if (data == nullptr && size > 0) {
        return false;
    }
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    if (!file) {
        return false;
    }
    if (size > 0) {
        file.write(reinterpret_cast<const char*>(data),
                   static_cast<std::streamsize>(size));
    }
    file.flush();
    return file.good();
}

bool write_text_file(const std::string& path, const std::string& text) {
    return write_bytes_file(path,
                            reinterpret_cast<const int8_t*>(text.data()),
                            text.size());
}

bool read_text_file(const std::string& path, std::string& out) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        return false;
    }
    std::ostringstream stream;
    stream << file.rdbuf();
    out = stream.str();
    return file.good() || file.eof();
}

void remove_snapshot_files(const std::string& prefix_dir,
                           const std::string& filename, size_t count) {
    for (size_t index = 0; index < count; ++index) {
        const std::string base =
            MNNFilePathConcat(prefix_dir, filename) + "_" +
            std::to_string(index);
        MNNRemoveFile((base + ".k").c_str());
        MNNRemoveFile((base + ".v").c_str());
        MNNRemoveFile((base + "_sync.k").c_str());
        MNNRemoveFile((base + "_sync.v").c_str());
    }
}

size_t round_up_size(size_t value, int align) {
    if (align <= 0) {
        return value;
    }
    const size_t a = static_cast<size_t>(align);
    return ((value + a - 1) / a) * a;
}

bool read_file_size(const std::string& path, size_t* out_size) {
    file_t file = MNNOpenFile(path.c_str(), MNN_FILE_READ);
    if (file == INVALID_FILE) {
        return false;
    }
    const size_t size = MNNGetFileSize(file);
    MNNCloseFile(file);
    if (size == INVALID_SIZE) {
        return false;
    }
    *out_size = size;
    return true;
}

bool copy_file(const std::string& src, const std::string& dst) {
    std::ifstream input(src, std::ios::binary);
    if (!input) {
        return false;
    }
    std::ofstream output(dst, std::ios::binary | std::ios::trunc);
    if (!output) {
        return false;
    }
    char buffer[1 << 20];
    while (input) {
        input.read(buffer, sizeof(buffer));
        const std::streamsize count = input.gcount();
        if (count > 0) {
            output.write(buffer, count);
        }
    }
    output.flush();
    return input.eof() && output.good();
}

bool read_whole_file(const std::string& path, size_t expected,
                     std::vector<int8_t>& out) {
    size_t size = 0;
    if (!read_file_size(path, &size) || size != expected) {
        return false;
    }
    out.resize(expected);
    if (expected == 0) {
        return true;
    }
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        return false;
    }
    input.read(reinterpret_cast<char*>(out.data()),
               static_cast<std::streamsize>(expected));
    return input.good() &&
           static_cast<size_t>(input.gcount()) == expected;
}

std::string serialize_layer_meta(const LayerMeta& meta) {
    std::ostringstream stream;
    stream << "mnnx-snapshot-v1 tokens=" << meta.tokens;
    if (meta.kind == LayerKind::Attention) {
        stream << " kind=attention heads=" << meta.heads
               << " head_dim=" << meta.head_dim << " bytes=" << meta.bytes
               << " lP=" << meta.lP << " hP=" << meta.hP
               << " upper=" << meta.upper
               << " flash=" << (meta.use_flash ? 1 : 0);
    } else {
        stream << " kind=linear conv=" << meta.conv_bytes
               << " recurrent=" << meta.recurrent_bytes;
    }
    return stream.str();
}

bool parse_u64(const std::string& value, uint64_t& out) {
    if (value.empty()) {
        return false;
    }
    char* end = nullptr;
    errno = 0;
    const unsigned long long parsed = std::strtoull(value.c_str(), &end, 10);
    if (errno != 0 || end == value.c_str() || *end != '\0') {
        return false;
    }
    out = static_cast<uint64_t>(parsed);
    return true;
}

bool parse_i64(const std::string& value, int64_t& out) {
    if (value.empty()) {
        return false;
    }
    char* end = nullptr;
    errno = 0;
    const long long parsed = std::strtoll(value.c_str(), &end, 10);
    if (errno != 0 || end == value.c_str() || *end != '\0') {
        return false;
    }
    out = static_cast<int64_t>(parsed);
    return true;
}

bool parse_layer_meta(const std::string& text, LayerMeta& out) {
    std::istringstream stream(text);
    std::string token;
    if (!(stream >> token) || token != "mnnx-snapshot-v1") {
        return false;
    }
    bool has_tokens = false;
    bool has_kind = false;
    while (stream >> token) {
        const auto separator = token.find('=');
        if (separator == std::string::npos) {
            return false;
        }
        const std::string key = token.substr(0, separator);
        const std::string value = token.substr(separator + 1);
        if (key == "tokens") {
            if (!parse_u64(value, out.tokens)) {
                return false;
            }
            has_tokens = true;
        } else if (key == "kind") {
            if (value == "attention") {
                out.kind = LayerKind::Attention;
            } else if (value == "linear") {
                out.kind = LayerKind::Linear;
            } else {
                return false;
            }
            has_kind = true;
        } else if (key == "heads" || key == "head_dim" || key == "bytes" ||
                   key == "lP" || key == "hP") {
            int64_t parsed = 0;
            if (!parse_i64(value, parsed) || parsed <= 0 ||
                parsed > std::numeric_limits<int>::max()) {
                return false;
            }
            if (key == "heads") {
                out.heads = static_cast<int>(parsed);
            } else if (key == "head_dim") {
                out.head_dim = static_cast<int>(parsed);
            } else if (key == "bytes") {
                out.bytes = static_cast<int>(parsed);
            } else if (key == "lP") {
                out.lP = static_cast<int>(parsed);
            } else {
                out.hP = static_cast<int>(parsed);
            }
        } else if (key == "upper") {
            if (!parse_u64(value, out.upper)) {
                return false;
            }
        } else if (key == "flash") {
            if (value == "1") {
                out.use_flash = true;
            } else if (value == "0") {
                out.use_flash = false;
            } else {
                return false;
            }
        } else if (key == "conv") {
            if (!parse_u64(value, out.conv_bytes)) {
                return false;
            }
        } else if (key == "recurrent") {
            if (!parse_u64(value, out.recurrent_bytes)) {
                return false;
            }
        } else {
            return false;
        }
    }
    return has_tokens && has_kind;
}

struct AttentionRestore {
    MNN::CPUKVCacheManager* manager = nullptr;
    std::string dst_key;
    std::string dst_value;
    std::string tmp_dir;
    std::string prefix_dir;
    size_t key_size = 0;
    size_t value_size = 0;
    size_t key_per_head = 0;
    size_t value_per_head = 0;
    int max_length = 0;
    size_t flash_upper = 0;
    file_t key_fd = INVALID_FILE;
    file_t value_fd = INVALID_FILE;
    int8_t* key_map = nullptr;
    int8_t* value_map = nullptr;
};

struct LinearRestore {
    MNN::StateCache* state = nullptr;
    std::vector<int8_t> conv;
    std::vector<int8_t> recurrent;
    bool has_recurrent = false;
};

void cleanup_attention_restore(std::vector<AttentionRestore>& restores) {
    for (auto& item : restores) {
        if (item.key_map != nullptr) {
            MNNUnmapFile(item.key_map, item.key_size);
            item.key_map = nullptr;
        }
        if (item.value_map != nullptr) {
            MNNUnmapFile(item.value_map, item.value_size);
            item.value_map = nullptr;
        }
        if (item.key_fd != INVALID_FILE) {
            MNNCloseFile(item.key_fd);
            item.key_fd = INVALID_FILE;
        }
        if (item.value_fd != INVALID_FILE) {
            MNNCloseFile(item.value_fd);
            item.value_fd = INVALID_FILE;
        }
        if (!item.dst_key.empty()) {
            std::remove(item.dst_key.c_str());
        }
        if (!item.dst_value.empty()) {
            std::remove(item.dst_value.c_str());
        }
    }
    restores.clear();
}

struct AttentionCleanupGuard {
    std::vector<AttentionRestore>* restores = nullptr;
    bool active = true;
    ~AttentionCleanupGuard() {
        if (active && restores != nullptr) {
            cleanup_attention_restore(*restores);
        }
    }
    void disarm() { active = false; }
};

bool path_under_dir(const std::string& path, const std::string& dir) {
    if (path.empty() || dir.empty()) {
        return false;
    }
    std::string prefix = dir;
    while (prefix.size() > 1 &&
           (prefix.back() == '/' || prefix.back() == '\\')) {
        prefix.pop_back();
    }
    if (path.size() <= prefix.size() ||
        path.compare(0, prefix.size(), prefix) != 0) {
        return false;
    }
    const char next = path[prefix.size()];
    return next == '/' || next == '\\';
}

void release_old_attention_manager(MNN::CPUKVCacheManager* manager,
                                   const std::string& prefix_dir,
                                   const std::string& tmp_dir) {
    const bool old_in_disk = (manager->*get(KvInDiskTag{}));
    const bool old_save_share = (manager->*get(SaveShareTag{}));
    const file_t old_key_fd = (manager->*get(KeyFdTag{}));
    const file_t old_value_fd = (manager->*get(ValueFdTag{}));
    const std::string old_key_path = (manager->*get(KeyPathTag{}));
    const std::string old_value_path = (manager->*get(ValuePathTag{}));
    manager->onClear();
    if (old_in_disk && old_save_share) {
        // onClear() skips removeKVCacheFile() for a shared prefix file and
        // therefore leaves its descriptors open. Close them without deleting
        // a file that may live under prefix_cache_path.
        if (old_key_fd != INVALID_FILE) {
            MNNCloseFile(old_key_fd);
        }
        if (old_value_fd != INVALID_FILE) {
            MNNCloseFile(old_value_fd);
        }
        if (path_under_dir(old_key_path, tmp_dir) &&
            !path_under_dir(old_key_path, prefix_dir)) {
            MNNRemoveFile(old_key_path.c_str());
        }
        if (path_under_dir(old_value_path, tmp_dir) &&
            !path_under_dir(old_value_path, prefix_dir)) {
            MNNRemoveFile(old_value_path.c_str());
        }
    }
    (manager->*get(KeyFdTag{})) = INVALID_FILE;
    (manager->*get(ValueFdTag{})) = INVALID_FILE;
    (manager->*get(KeyPathTag{})).clear();
    (manager->*get(ValuePathTag{})).clear();
    (manager->*get(MapKeyTag{})) = nullptr;
    (manager->*get(MapValueTag{})) = nullptr;
    (manager->*get(SaveShareTag{})) = false;
    (manager->*get(PastLengthTag{})) = 0;
    (manager->*get(MaxLengthTag{})) = 0;
    (manager->*get(PastKeyTag{})).reset();
    (manager->*get(PastValueTag{})).reset();
}

} // namespace

extern "C" MnnxStatus mnnx_llm_prefix_cache_has_linear_attention(
    const MnnxLlm* llm, bool* out_has_linear_attention) {
    if (out_has_linear_attention == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    *out_has_linear_attention = false;
    const MnnxStatus ready = mnnx_internal_require_llm(llm, true);
    if (ready != MNNX_OK) {
        return ready;
    }
    try {
        MNN::Transformer::Llm* engine = llm->llm;
        PrefixLayout layout;
        if (!inspect_layout(engine, layout)) {
            return MNNX_ERROR_OPERATION_FAILED;
        }
        *out_has_linear_attention = layout.has_linear_attention;
        return MNNX_OK;
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_llm_reset_prefix_cache_state(MnnxLlm* llm) {
    const MnnxStatus ready = mnnx_internal_require_llm(llm, true);
    if (ready != MNNX_OK) {
        return ready;
    }
    try {
        MNN::Transformer::Llm* engine = llm->llm;
        reset_prefix_fields(engine);
        auto meta = (engine->*get(LlmMetaTag{}));
        if (meta) {
            meta->file_name.clear();
            meta->file_flag = MNN::KVMeta::NoChange;
            meta->seqlen_in_disk = 0;
            meta->layer_index = 0;
            meta->remove = 0;
            meta->add = 0;
            meta->reserve = nullptr;
            meta->n_reserve = 0;
            meta->reserveHost.clear();
        }
        return MNNX_OK;
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_llm_save_prefix_cache_file(MnnxLlm* llm,
                                                      const char* filename) {
    const MnnxStatus ready = mnnx_internal_require_llm(llm, true);
    if (ready != MNNX_OK) {
        return ready;
    }
    if (filename == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    if (filename[0] == '\0') {
        return MNNX_ERROR_INVALID_ARGUMENT;
    }
    try {
        MNN::Transformer::Llm* engine = llm->llm;
        if (engine->*get(LlmPrefixModeTag{})) {
            return MNNX_ERROR_INVALID_STATE;
        }
        auto module = (engine->*get(LlmModuleTag{}));
        auto meta = (engine->*get(LlmMetaTag{}));
        if (!module || !meta) {
            return MNNX_ERROR_INVALID_STATE;
        }
        {
            std::lock_guard<std::mutex> lock(llm->config->mutex);
            if (!llm->config->config->kvcache_mmap()) {
                return MNNX_ERROR_INVALID_STATE;
            }
            if (MNN::AttentionConfig::parseAttentionOption(
                    llm->config->config->attention_mode())
                    .quantizedKVCache()) {
                return MNNX_ERROR_OPERATION_FAILED;
            }
            if (llm->config->config->config_.contains("ple_ngram")) {
                return MNNX_ERROR_OPERATION_FAILED;
            }
        }
        if (meta->previous == 0 || meta->remove != 0 || meta->add != 0 ||
            meta->file_flag != MNN::KVMeta::NoChange) {
            return MNNX_ERROR_INVALID_STATE;
        }
        PrefixLayout layout;
        if (!inspect_layout(engine, layout)) {
            return MNNX_ERROR_OPERATION_FAILED;
        }
        std::vector<SnapshotLayer> layers;
        switch (collect_layers(module.get(), layout, layers)) {
            case CollectStatus::Ok:
                break;
            case CollectStatus::Uninitialized:
                return MNNX_ERROR_INVALID_STATE;
            case CollectStatus::Unsupported:
                return MNNX_ERROR_OPERATION_FAILED;
        }
        if (layers.empty()) {
            return MNNX_ERROR_OPERATION_FAILED;
        }
        std::string prefix_dir;
        if (!require_shared_prefix_dir(layers, prefix_dir)) {
            return MNNX_ERROR_INVALID_STATE;
        }
        if (!MNNCreateDir(prefix_dir.c_str())) {
            return MNNX_ERROR_OPERATION_FAILED;
        }

        const uint64_t saved_tokens = static_cast<uint64_t>(meta->previous);
        if (saved_tokens >
            static_cast<uint64_t>(std::numeric_limits<int>::max())) {
            return MNNX_ERROR_OPERATION_FAILED;
        }
        std::vector<const int8_t*> key_ptrs;
        std::vector<const int8_t*> value_ptrs;
        std::vector<size_t> key_sizes;
        std::vector<size_t> value_sizes;
        std::vector<LayerMeta> metas;
        key_ptrs.reserve(layers.size());
        value_ptrs.reserve(layers.size());
        key_sizes.reserve(layers.size());
        value_sizes.reserve(layers.size());
        metas.reserve(layers.size());

        for (const auto& layer : layers) {
            LayerMeta layer_meta;
            layer_meta.tokens = saved_tokens;
            layer_meta.kind = layer.kind;
            if (layer.kind == LayerKind::Attention) {
                MNN::CPUKVCacheManager* manager = layer.attention;
                if (manager == nullptr || !(manager->*get(KvInDiskTag{}))) {
                    return MNNX_ERROR_INVALID_STATE;
                }
                const int kv_heads = (manager->*get(KvHeadsTag{}));
                const int head_dim = (manager->*get(HeadDimTag{}));
                const int bytes = (manager->*get(BytesTag{}));
                const int lP = (manager->*get(PackLTag{}));
                const int hP = (manager->*get(PackHPackTag{}));
                if (kv_heads <= 0 || head_dim <= 0 || bytes <= 0 || lP <= 0 ||
                    hP <= 0) {
                    return MNNX_ERROR_INVALID_STATE;
                }
                if (manager->*get(KeyQuantTag{}) !=
                        MNN::AttentionConfig::Quant::None ||
                    (manager->*get(ValueQuantTag{})) !=
                        MNN::AttentionConfig::Quant::None) {
                    return MNNX_ERROR_OPERATION_FAILED;
                }
                if (manager->*get(ManagerMetaTag{}) != meta.get() ||
                    (manager->*get(PastLengthTag{})) <= 0 ||
                    static_cast<uint64_t>(manager->*get(PastLengthTag{})) !=
                        saved_tokens) {
                    return MNNX_ERROR_INVALID_STATE;
                }
                const file_t key_fd = (manager->*get(KeyFdTag{}));
                const file_t value_fd = (manager->*get(ValueFdTag{}));
                const int8_t* key_map = (manager->*get(MapKeyTag{}));
                const int8_t* value_map = (manager->*get(MapValueTag{}));
                if (key_fd == INVALID_FILE || value_fd == INVALID_FILE ||
                    key_map == nullptr || value_map == nullptr) {
                    return MNNX_ERROR_INVALID_STATE;
                }
                const size_t key_per_head = (manager->*get(KeyPerHeadTag{}));
                const size_t value_per_head = (manager->*get(ValuePerHeadTag{}));
                const size_t key_size =
                    key_per_head * static_cast<size_t>(kv_heads);
                const size_t value_size =
                    value_per_head * static_cast<size_t>(kv_heads);
                const size_t raw_key_size = MNNGetFileSize(key_fd);
                const size_t raw_value_size = MNNGetFileSize(value_fd);
                if (key_size == 0 || value_size == 0 ||
                    raw_key_size == INVALID_SIZE ||
                    raw_value_size == INVALID_SIZE ||
                    raw_key_size < key_size || raw_value_size < value_size) {
                    return MNNX_ERROR_INVALID_STATE;
                }
                const bool use_flash = (manager->*get(UseFlashTag{}));
                const size_t upper = (manager->*get(FlashUpperKvTag{}));
                if (upper == 0) {
                    return MNNX_ERROR_INVALID_STATE;
                }
                if (use_flash &&
                    upper != (manager->*get(FlashChunkKvTag{}))()) {
                    return MNNX_ERROR_INVALID_STATE;
                }
                layer_meta.heads = kv_heads;
                layer_meta.head_dim = head_dim;
                layer_meta.bytes = bytes;
                layer_meta.lP = lP;
                layer_meta.hP = hP;
                layer_meta.upper = static_cast<uint64_t>(upper);
                layer_meta.use_flash = use_flash;
                key_ptrs.push_back(key_map);
                value_ptrs.push_back(value_map);
                key_sizes.push_back(key_size);
                value_sizes.push_back(value_size);
            } else {
                MNN::StateCache* state = layer.linear;
                if (state == nullptr || state->mConvState == nullptr) {
                    return MNNX_ERROR_INVALID_STATE;
                }
                const int8_t* conv_data =
                    state->mConvState->host<int8_t>();
                const size_t conv_bytes =
                    static_cast<size_t>(state->mConvState->elementSize());
                if (conv_data == nullptr || conv_bytes == 0) {
                    return MNNX_ERROR_INVALID_STATE;
                }
                layer_meta.conv_bytes = static_cast<uint64_t>(conv_bytes);
                const int8_t* recurrent_data = nullptr;
                size_t recurrent_bytes = 0;
                if (state->mRecurrentState != nullptr) {
                    recurrent_data =
                        state->mRecurrentState->host<int8_t>();
                    recurrent_bytes = static_cast<size_t>(
                        state->mRecurrentState->elementSize());
                    if (recurrent_data == nullptr || recurrent_bytes == 0) {
                        return MNNX_ERROR_INVALID_STATE;
                    }
                    layer_meta.recurrent_bytes =
                        static_cast<uint64_t>(recurrent_bytes);
                }
                key_ptrs.push_back(conv_data);
                value_ptrs.push_back(recurrent_data);
                key_sizes.push_back(conv_bytes);
                value_sizes.push_back(recurrent_bytes);
            }
            metas.push_back(layer_meta);
        }

        bool ok = true;
        for (size_t index = 0; index < layers.size(); ++index) {
            const std::string base =
                MNNFilePathConcat(prefix_dir, filename) + "_" +
                std::to_string(index);
            const std::string marker = serialize_layer_meta(metas[index]);
            if (layers[index].kind == LayerKind::Attention) {
                ok = write_bytes_file(base + ".k", key_ptrs[index],
                                      key_sizes[index]) &&
                     write_bytes_file(base + ".v", value_ptrs[index],
                                      value_sizes[index]) &&
                     write_text_file(base + "_sync.k", marker) &&
                     write_text_file(base + "_sync.v", marker);
            } else {
                MNNRemoveFile((base + ".v").c_str());
                MNNRemoveFile((base + "_sync.v").c_str());
                ok = write_bytes_file(base + ".k", key_ptrs[index],
                                      key_sizes[index]) &&
                     write_text_file(base + "_sync.k", marker);
                if (ok && value_ptrs[index] != nullptr &&
                    value_sizes[index] > 0) {
                    ok = write_bytes_file(base + ".v", value_ptrs[index],
                                          value_sizes[index]) &&
                         write_text_file(base + "_sync.v", marker);
                }
            }
            if (!ok) {
                break;
            }
        }
        if (!ok) {
            remove_snapshot_files(prefix_dir, filename, layers.size());
            return MNNX_ERROR_OPERATION_FAILED;
        }
        const int layer_nums = meta->layer_nums;
        for (size_t index = layers.size();
             index < static_cast<size_t>(std::max(layer_nums, 0)); ++index) {
            const std::string base =
                MNNFilePathConcat(prefix_dir, filename) + "_" +
                std::to_string(index);
            MNNRemoveFile((base + ".k").c_str());
            MNNRemoveFile((base + ".v").c_str());
            MNNRemoveFile((base + "_sync.k").c_str());
            MNNRemoveFile((base + "_sync.v").c_str());
        }
        return MNNX_OK;
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_llm_load_prefix_cache_file(
    MnnxLlm* llm, const char* filename, const int32_t* base_tokens,
    size_t base_count) {
    const MnnxStatus ready = mnnx_internal_require_llm(llm, true);
    if (ready != MNNX_OK) {
        return ready;
    }
    if (filename == nullptr || base_tokens == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    if (filename[0] == '\0' || base_count == 0 ||
        base_count > static_cast<size_t>(std::numeric_limits<int>::max())) {
        return MNNX_ERROR_INVALID_ARGUMENT;
    }
    for (size_t i = 0; i < base_count; ++i) {
        if (base_tokens[i] < 0) {
            return MNNX_ERROR_INVALID_ARGUMENT;
        }
    }
    try {
        MNN::Transformer::Llm* engine = llm->llm;
        if (engine->*get(LlmPrefixModeTag{})) {
            return MNNX_ERROR_INVALID_STATE;
        }
        auto module = (engine->*get(LlmModuleTag{}));
        auto meta = (engine->*get(LlmMetaTag{}));
        if (!module || !meta) {
            return MNNX_ERROR_INVALID_STATE;
        }
        {
            std::lock_guard<std::mutex> lock(llm->config->mutex);
            if (!llm->config->config->kvcache_mmap()) {
                return MNNX_ERROR_INVALID_STATE;
            }
            if (MNN::AttentionConfig::parseAttentionOption(
                    llm->config->config->attention_mode())
                    .quantizedKVCache()) {
                return MNNX_ERROR_INVALID_STATE;
            }
            if (llm->config->config->config_.contains("ple_ngram")) {
                return MNNX_ERROR_INVALID_STATE;
            }
        }
        auto* context =
            const_cast<MNN::Transformer::LlmContext*>(engine->getContext());
        if (context == nullptr) {
            return MNNX_ERROR_INVALID_STATE;
        }
        PrefixLayout layout;
        if (!inspect_layout(engine, layout)) {
            return MNNX_ERROR_INVALID_STATE;
        }
        std::vector<SnapshotLayer> layers;
        switch (collect_layers(module.get(), layout, layers)) {
            case CollectStatus::Ok:
                break;
            case CollectStatus::Uninitialized:
            case CollectStatus::Unsupported:
                return MNNX_ERROR_INVALID_STATE;
        }
        if (layers.empty()) {
            return MNNX_ERROR_INVALID_STATE;
        }
        std::string prefix_dir;
        if (!require_shared_prefix_dir(layers, prefix_dir)) {
            return MNNX_ERROR_INVALID_STATE;
        }

        static std::atomic<unsigned long long> counter{0};
        const unsigned long long serial = counter.fetch_add(1);
        const auto stamp = static_cast<unsigned long long>(
            std::chrono::steady_clock::now().time_since_epoch().count());
        const std::string unique =
            "mnnx_restore_" +
            std::to_string(static_cast<unsigned long long>(
                reinterpret_cast<uintptr_t>(engine))) +
            "_" + std::to_string(stamp) + "_" + std::to_string(serial);

        std::vector<AttentionRestore> attention;
        std::vector<LinearRestore> linear;
        attention.reserve(layers.size());
        linear.reserve(layers.size());
        AttentionCleanupGuard cleanup_guard{&attention, true};

        bool has_metadata = false;
        bool has_empty_marker = false;
        uint64_t saved_tokens = 0;
        for (size_t index = 0; index < layers.size(); ++index) {
            const SnapshotLayer& layer = layers[index];
            const std::string base =
                MNNFilePathConcat(prefix_dir, filename) + "_" +
                std::to_string(index);
            const std::string key_path = base + ".k";
            const std::string value_path = base + ".v";
            const std::string sync_key_path = base + "_sync.k";
            const std::string sync_value_path = base + "_sync.v";
            if (!file_nonempty(key_path) ||
                !MNNFileExist(sync_key_path.c_str())) {
                return MNNX_ERROR_OPERATION_FAILED;
            }
            const bool has_value = MNNFileExist(value_path.c_str());
            const bool has_sync_value = MNNFileExist(sync_value_path.c_str());
            if (has_value != layer.needs_value ||
                has_sync_value != layer.needs_value ||
                (layer.needs_value && !file_nonempty(value_path))) {
                return MNNX_ERROR_OPERATION_FAILED;
            }
            std::string marker_text;
            if (!read_text_file(sync_key_path, marker_text)) {
                return MNNX_ERROR_OPERATION_FAILED;
            }
            LayerMeta layer_meta;
            if (!marker_text.empty()) {
                if (has_empty_marker) {
                    return MNNX_ERROR_OPERATION_FAILED;
                }
                if (!parse_layer_meta(marker_text, layer_meta) ||
                    layer_meta.kind != layer.kind ||
                    layer_meta.tokens == 0) {
                    return MNNX_ERROR_OPERATION_FAILED;
                }
                if (!has_metadata) {
                    has_metadata = true;
                    saved_tokens = layer_meta.tokens;
                } else if (saved_tokens != layer_meta.tokens) {
                    return MNNX_ERROR_OPERATION_FAILED;
                }
                if (base_count > saved_tokens) {
                    return MNNX_ERROR_OPERATION_FAILED;
                }
                if (layout.has_linear_attention &&
                    base_count != saved_tokens) {
                    return MNNX_ERROR_OPERATION_FAILED;
                }
            } else {
                if (has_metadata) {
                    return MNNX_ERROR_OPERATION_FAILED;
                }
                has_empty_marker = true;
            }
            if (layer.kind == LayerKind::Attention) {
                MNN::CPUKVCacheManager* manager = layer.attention;
                if (manager == nullptr) {
                    return MNNX_ERROR_OPERATION_FAILED;
                }
                const int kv_heads = (manager->*get(KvHeadsTag{}));
                const int head_dim = (manager->*get(HeadDimTag{}));
                const int bytes = (manager->*get(BytesTag{}));
                const int lP = (manager->*get(PackLTag{}));
                const int hP = (manager->*get(PackHPackTag{}));
                if (kv_heads <= 0 || head_dim <= 0 || bytes <= 0 || lP <= 0 ||
                    hP <= 0) {
                    return MNNX_ERROR_INVALID_STATE;
                }
                if (manager->*get(KeyQuantTag{}) !=
                        MNN::AttentionConfig::Quant::None ||
                    (manager->*get(ValueQuantTag{})) !=
                        MNN::AttentionConfig::Quant::None) {
                    return MNNX_ERROR_INVALID_STATE;
                }
                const auto* config = manager->config();
                if (config == nullptr || config->mKVCacheDir.empty()) {
                    return MNNX_ERROR_INVALID_STATE;
                }
                const bool use_flash = (manager->*get(UseFlashTag{}));
                const size_t expected_upper =
                    use_flash ? (manager->*get(FlashChunkKvTag{}))() : 0;
                if (use_flash && expected_upper == 0) {
                    return MNNX_ERROR_INVALID_STATE;
                }
                if (has_metadata) {
                    if (layer_meta.heads != kv_heads ||
                        layer_meta.head_dim != head_dim ||
                        layer_meta.bytes != bytes ||
                        layer_meta.lP != lP || layer_meta.hP != hP ||
                        layer_meta.use_flash != use_flash ||
                        (use_flash &&
                         layer_meta.upper != expected_upper)) {
                        return MNNX_ERROR_OPERATION_FAILED;
                    }
                }
                size_t key_size = 0;
                size_t value_size = 0;
                if (!read_file_size(key_path, &key_size) ||
                    !read_file_size(value_path, &value_size) ||
                    key_size == 0 || value_size == 0) {
                    return MNNX_ERROR_OPERATION_FAILED;
                }
                const size_t heads = static_cast<size_t>(kv_heads);
                if (key_size % heads != 0 || value_size % heads != 0) {
                    return MNNX_ERROR_OPERATION_FAILED;
                }
                const size_t key_unit =
                    heads * round_up_size(static_cast<size_t>(head_dim), lP) *
                    static_cast<size_t>(bytes);
                const size_t value_unit =
                    heads * round_up_size(static_cast<size_t>(head_dim), hP) *
                    static_cast<size_t>(bytes);
                if (key_unit == 0 || value_unit == 0 ||
                    key_size % key_unit != 0 ||
                    value_size % value_unit != 0) {
                    return MNNX_ERROR_OPERATION_FAILED;
                }
                const size_t old_key_max = key_size / key_unit;
                const size_t old_value_max = value_size / value_unit;
                const size_t old_max = std::min(old_key_max, old_value_max);
                if (old_max < base_count ||
                    old_max >
                        static_cast<size_t>(std::numeric_limits<int>::max())) {
                    return MNNX_ERROR_OPERATION_FAILED;
                }
                if (has_metadata) {
                    if (saved_tokens > old_max) {
                        return MNNX_ERROR_OPERATION_FAILED;
                    }
                    if (!use_flash &&
                        (layer_meta.upper == 0 ||
                         layer_meta.upper > old_max)) {
                        return MNNX_ERROR_OPERATION_FAILED;
                    }
                }
                const size_t flash_upper =
                    use_flash ? expected_upper : old_max;
                if (flash_upper == 0) {
                    return MNNX_ERROR_OPERATION_FAILED;
                }
                AttentionRestore staged;
                staged.manager = manager;
                staged.prefix_dir = prefix_dir;
                staged.tmp_dir = config->mKVCacheDir;
                staged.key_size = key_size;
                staged.value_size = value_size;
                staged.key_per_head = key_size / heads;
                staged.value_per_head = value_size / heads;
                staged.max_length = static_cast<int>(old_max);
                staged.flash_upper = flash_upper;
                staged.dst_key = MNNFilePathConcat(
                                     staged.tmp_dir,
                                     unique + "_" + std::to_string(index) +
                                         ".k");
                staged.dst_value = MNNFilePathConcat(
                                       staged.tmp_dir,
                                       unique + "_" + std::to_string(index) +
                                           ".v");
                if (!copy_file(key_path, staged.dst_key) ||
                    !copy_file(value_path, staged.dst_value)) {
                    std::remove(staged.dst_key.c_str());
                    std::remove(staged.dst_value.c_str());
                    return MNNX_ERROR_OPERATION_FAILED;
                }
                attention.push_back(std::move(staged));
            } else {
                MNN::StateCache* state = layer.linear;
                if (state == nullptr || state->mConvState == nullptr) {
                    return MNNX_ERROR_INVALID_STATE;
                }
                LinearRestore staged;
                staged.state = state;
                const size_t conv_bytes =
                    static_cast<size_t>(state->mConvState->elementSize());
                if (has_metadata &&
                    layer_meta.conv_bytes != conv_bytes) {
                    return MNNX_ERROR_OPERATION_FAILED;
                }
                if (!read_whole_file(key_path, conv_bytes, staged.conv)) {
                    return MNNX_ERROR_OPERATION_FAILED;
                }
                if (state->mRecurrentState != nullptr) {
                    const size_t recurrent_bytes = static_cast<size_t>(
                        state->mRecurrentState->elementSize());
                    if (has_metadata &&
                        layer_meta.recurrent_bytes != recurrent_bytes) {
                        return MNNX_ERROR_OPERATION_FAILED;
                    }
                    if (!read_whole_file(value_path, recurrent_bytes,
                                         staged.recurrent)) {
                        return MNNX_ERROR_OPERATION_FAILED;
                    }
                    staged.has_recurrent = true;
                } else if (has_metadata &&
                           layer_meta.recurrent_bytes != 0) {
                    return MNNX_ERROR_OPERATION_FAILED;
                }
                linear.push_back(std::move(staged));
            }
        }

        for (auto& item : attention) {
            if (!MNNCreateDir(item.tmp_dir.c_str())) {
                return MNNX_ERROR_OPERATION_FAILED;
            }
            item.key_fd =
                MNNOpenFile(item.dst_key.c_str(), MNN_FILE_WRITE);
            item.value_fd =
                MNNOpenFile(item.dst_value.c_str(), MNN_FILE_WRITE);
            if (item.key_fd == INVALID_FILE ||
                item.value_fd == INVALID_FILE) {
                return MNNX_ERROR_OPERATION_FAILED;
            }
            item.key_map =
                static_cast<int8_t*>(MNNMmapFile(item.key_fd, item.key_size));
            item.value_map = static_cast<int8_t*>(
                MNNMmapFile(item.value_fd, item.value_size));
            if (item.key_map == nullptr || item.value_map == nullptr) {
                return MNNX_ERROR_OPERATION_FAILED;
            }
        }

        // All failure points are now passed; install the prepared state into
        // the live managers. The cleanup guard is disarmed because the
        // managers take ownership of the mapped files and descriptors.
        cleanup_guard.disarm();
        for (auto& item : attention) {
            MNN::CPUKVCacheManager* manager = item.manager;
            release_old_attention_manager(manager, item.prefix_dir,
                                          item.tmp_dir);
            (manager->*get(KeyFdTag{})) = item.key_fd;
            (manager->*get(ValueFdTag{})) = item.value_fd;
            (manager->*get(KeyPathTag{})) = item.dst_key;
            (manager->*get(ValuePathTag{})) = item.dst_value;
            (manager->*get(MapKeyTag{})) = item.key_map;
            (manager->*get(MapValueTag{})) = item.value_map;
            (manager->*get(KvInDiskTag{})) = true;
            (manager->*get(SaveShareTag{})) = false;
            (manager->*get(PastLengthTag{})) = static_cast<int>(base_count);
            (manager->*get(MaxLengthTag{})) = item.max_length;
            (manager->*get(KeyPerHeadTag{})) = item.key_per_head;
            (manager->*get(ValuePerHeadTag{})) = item.value_per_head;
            (manager->*get(FlashUpperKvTag{})) = item.flash_upper;
            (manager->*get(ManagerMetaTag{})) = meta.get();
            (manager->*get(PastKeyTag{})).reset();
            (manager->*get(PastValueTag{})).reset();
        }
        for (auto& item : linear) {
            MNN::StateCache* state = item.state;
            std::memcpy(state->mConvState->host<int8_t>(), item.conv.data(),
                        item.conv.size());
            if (item.has_recurrent &&
                state->mRecurrentState != nullptr) {
                std::memcpy(state->mRecurrentState->host<int8_t>(),
                            item.recurrent.data(), item.recurrent.size());
            }
            state->mPrefixLayerIndex = -1;
        }

        meta->previous = base_count;
        meta->remove = 0;
        meta->add = 0;
        meta->reserve = nullptr;
        meta->n_reserve = 0;
        meta->reserveHost.clear();
        meta->file_name.clear();
        meta->file_flag = MNN::KVMeta::NoChange;
        meta->seqlen_in_disk = 0;
        meta->layer_index = 0;
        meta->capacity = 0;
        meta->spec_block = 0;
        ++meta->prefix_session_id;
        reset_prefix_fields(engine);

        {
            std::lock_guard<std::mutex> lock(context->mutex);
            context->history_tokens.assign(base_tokens,
                                           base_tokens + base_count);
            context->output_tokens.clear();
            context->generate_str.clear();
            context->end_with.clear();
            context->all_seq_len = static_cast<int>(base_count);
            context->gen_seq_len = 0;
            context->prompt_len = 0;
            context->current_token = -1;
            context->status = MNN::Transformer::LlmStatus::RUNNING;
            context->os = nullptr;
        }
        return MNNX_OK;
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

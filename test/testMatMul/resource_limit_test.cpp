#include <iostream>
#include <vector>
#include <numeric>
#include <chrono>
#include <thread>
#include <string>
#include <iomanip>
#include "acl/acl.h"
#include "aclnnop/aclnn_matmul.h"

#define CHECK_RET(cond, return_expr) \
    do { \
        if (!(cond)) { \
            printf("%s\n", aclGetRecentErrMsg()); \
            return_expr; \
        } \
    } while (0)

#define LOG_PRINT(message, ...) \
    do { \
        printf("[Process %s] " message, processName.c_str(), ##__VA_ARGS__); \
    } while (0)

// 全局变量用于标识进程
std::string processName = "MAIN";

int64_t GetShapeSize(const std::vector<int64_t>& shape) {
    int64_t shape_size = 1;
    for (auto i : shape) {
        shape_size *= i;
    }
    return shape_size;
}

int Init(int32_t deviceId, aclrtStream* stream) {
    // 固定写法,AscendCL初始化
    auto ret = aclInit("");
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
    return 0;
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const
    std::vector<int64_t>& shape, void** deviceAddr,
    aclDataType dataType, aclTensor** tensor) {
    auto size = GetShapeSize(shape) * sizeof(T);
    // 调用aclrtMalloc申请device侧内存
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);

    // 调用aclrtMemcpy将host侧数据拷贝到device侧内存上
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);
    
    // 计算连续tensor的strides
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    
    // 调用aclCreateTensor接口创建aclTensor
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType,
        strides.data(), 0, aclFormat::ACL_FORMAT_ND,
        shape.data(), shape.size(), *deviceAddr);
    return 0;
}

// 获取当前资源限制
void PrintCurrentResourceLimit(int32_t deviceId) {
    uint32_t cubeLimit = 0, vectorLimit = 0;
    auto ret = aclrtGetDeviceResLimit(deviceId, ACL_DEV_RES_CUBE, &cubeLimit);
    if (ret == ACL_SUCCESS) {
        LOG_PRINT("Current Cube limit: %u\n", cubeLimit);
    }
    ret = aclrtGetDeviceResLimit(deviceId, ACL_DEV_RES_VECTOR, &vectorLimit);
    if (ret == ACL_SUCCESS) {
        LOG_PRINT("Current Vector limit: %u\n", vectorLimit);
    }
}

// 高负载矩阵乘法测试 - 增大矩阵维度以占满AI Core
int HighLoadMatMulTest(int32_t deviceId, aclrtStream stream, int iterations = 100) {
    LOG_PRINT("Starting high load MatMul test with %d iterations...\n", iterations);
    
    // 大幅增加矩阵维度以产生高负载 - 从 4x2 @ 2x3 增加到 1024x1024 @ 1024x1024
    std::vector<int64_t> selfShape = {1024, 1024};  // Shape (m, k)
    std::vector<int64_t> otherShape = {1024, 1024}; // Shape (k, n)
    std::vector<int64_t> outShape = {1024, 1024};   // Shape (m, n)

    void* selfDeviceAddr = nullptr;
    void* otherDeviceAddr = nullptr;
    void* outDeviceAddr = nullptr;
    aclTensor* self = nullptr;
    aclTensor* other = nullptr;
    aclTensor* out = nullptr;

    // 生成随机数据以填充大矩阵
    auto selfSize = GetShapeSize(selfShape);
    auto otherSize = GetShapeSize(otherShape);
    auto outSize = GetShapeSize(outShape);
    
    std::vector<float> selfHostData(selfSize);
    std::vector<float> otherHostData(otherSize);
    std::vector<float> outHostData(outSize, 0);

    // 初始化数据（简单的递增序列）
    for (int64_t i = 0; i < selfSize; i++) {
        selfHostData[i] = static_cast<float>(i % 100) / 100.0f;
    }
    for (int64_t i = 0; i < otherSize; i++) {
        otherHostData[i] = static_cast<float>((i + 1) % 100) / 100.0f;
    }

    // 创建tensors
    auto ret = CreateAclTensor(selfHostData, selfShape, &selfDeviceAddr, ACL_FLOAT, &self);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(otherHostData, otherShape, &otherDeviceAddr, ACL_FLOAT, &other);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(outHostData, outShape, &outDeviceAddr, ACL_FLOAT, &out);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 记录开始时间
    auto startTime = std::chrono::high_resolution_clock::now();
    
    LOG_PRINT("Starting %d iterations of 1024x1024 MatMul operations...\n", iterations);
    
    // 执行多次矩阵乘法以产生持续高负载
    for (int iter = 0; iter < iterations; iter++) {
        uint64_t workspaceSize = 0;
        aclOpExecutor* executor;
        int8_t cubeMathType = 0;
        
        // 调用aclnnMatMul第一段接口
        ret = aclnnMatmulGetWorkspaceSize(self, other, out, cubeMathType, &workspaceSize, &executor);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnMatMulGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

        // 根据第一段接口计算出的workspaceSize申请device内存
        void* workspaceAddr = nullptr;
        if (workspaceSize > 0) {
            ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
            CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret;);
        }
        
        //  调用aclnnMatMul第二段接口
        ret = aclnnMatmul(workspaceAddr, workspaceSize, executor, stream);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnMatMul failed. ERROR: %d\n", ret); return ret);

        // 同步等待任务执行结束
        ret = aclrtSynchronizeStream(stream);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

        if (workspaceSize > 0) {
            aclrtFree(workspaceAddr);
        }
        
        // 每10次迭代输出进度
        if ((iter + 1) % 10 == 0) {
            LOG_PRINT("Completed %d/%d iterations\n", iter + 1, iterations);
        }
    }

    // 记录结束时间并计算耗时
    auto endTime = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(endTime - startTime);
    
    LOG_PRINT("High load test completed! Time taken: %lld ms\n", duration.count());
    LOG_PRINT("Average time per iteration: %.2f ms\n", static_cast<double>(duration.count()) / iterations);

    // 释放资源
    aclDestroyTensor(self);
    aclDestroyTensor(other);
    aclDestroyTensor(out);
    aclrtFree(selfDeviceAddr);
    aclrtFree(otherDeviceAddr);
    aclrtFree(outDeviceAddr);

    return 0;
}

// 测试资源限制功能
int TestResourceLimit(int32_t deviceId, bool enableLimit, uint32_t cubeLimit = 0, uint32_t vectorLimit = 0) {
    LOG_PRINT("=== Resource Limit Test (Limit %s) ===\n", enableLimit ? "ENABLED" : "DISABLED");
    
    if (enableLimit) {
        LOG_PRINT("Setting resource limits - Cube: %u, Vector: %u\n", cubeLimit, vectorLimit);
        
        // 设置Cube资源限制
        if (cubeLimit > 0) {
            auto ret = aclrtSetDeviceResLimit(deviceId, ACL_DEV_RES_CUBE, cubeLimit);
            CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDeviceResLimit for CUBE failed. ERROR: %d\n", ret); return ret);
        }
        
        // 设置Vector资源限制
        if (vectorLimit > 0) {
            auto ret = aclrtSetDeviceResLimit(deviceId, ACL_DEV_RES_VECTOR, vectorLimit);
            CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDeviceResLimit for VECTOR failed. ERROR: %d\n", ret); return ret);
        }
    } else {
        // 重置资源限制
        LOG_PRINT("Resetting resource limits to default\n");
        auto ret = aclrtResetDeviceResLimit(deviceId);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtResetDeviceResLimit failed. ERROR: %d\n", ret); return ret);
    }
    
    // 打印当前资源限制
    PrintCurrentResourceLimit(deviceId);
    
    return 0;
}

int main(int argc, char* argv[]) {
    // 通过命令行参数区分不同的进程
    if (argc > 1) {
        processName = std::string(argv[1]);
    }
    
    LOG_PRINT("Resource Limit Test Starting...\n");
    
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == 0, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    // 打印初始资源限制
    LOG_PRINT("Initial resource limits:\n");
    PrintCurrentResourceLimit(deviceId);
    
    // 实验1: 无资源限制的基准测试
    LOG_PRINT("\n=== Experiment 1: Baseline Test (No Resource Limit) ===\n");
    TestResourceLimit(deviceId, false);
    HighLoadMatMulTest(deviceId, stream, 50);  // 50次迭代作为基准
    
    // 实验2: 设置资源限制为一半
    LOG_PRINT("\n=== Experiment 2: Resource Limited Test (50%% Resources) ===\n");
    TestResourceLimit(deviceId, true, 10, 10);  // 假设默认是32，设置为一半
    HighLoadMatMulTest(deviceId, stream, 50);
    
    // 实验3: 设置更严格的资源限制
    LOG_PRINT("\n=== Experiment 3: Strict Resource Limited Test (25%% Resources) ===\n");
    TestResourceLimit(deviceId, true, 5, 5);   // 设置为四分之一
    HighLoadMatMulTest(deviceId, stream, 50);
    
    // 实验4: 恢复默认资源限制
    LOG_PRINT("\n=== Experiment 4: Reset to Default Resources ===\n");
    TestResourceLimit(deviceId, false);
    HighLoadMatMulTest(deviceId, stream, 50);  // 较少迭代验证恢复
    
    // 清理资源
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    
    LOG_PRINT("Resource Limit Test Completed!\n");
    return 0;
}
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
    auto ret = aclrtGetDeviceResLimit(deviceId, ACL_RT_DEV_RES_CUBE_CORE , &cubeLimit);
    if (ret == ACL_SUCCESS) {
        LOG_PRINT("Check current Cube limit: %u\n", cubeLimit);
    }
    ret = aclrtGetDeviceResLimit(deviceId, ACL_RT_DEV_RES_VECTOR_CORE, &vectorLimit);
    if (ret == ACL_SUCCESS) {
        LOG_PRINT("Check current Vector limit: %u\n", vectorLimit);
    }
}

// 预先准备所有tensors和数据 - 关键改进
int PrepareMatMulData(int32_t deviceId, aclrtStream stream,
                      void** selfDeviceAddr, void** otherDeviceAddr, void** outDeviceAddr,
                      aclTensor** self, aclTensor** other, aclTensor** out,
                      std::vector<int64_t>& selfShape, std::vector<int64_t>& otherShape, 
                      std::vector<int64_t>& outShape) {
    LOG_PRINT("Preparing MatMul data structures...\n");
    
    // 大幅增加矩阵维度以产生高负载
    int64_t M = 8192;  
    selfShape = {M, M};  // Shape (m, k)
    otherShape = {M, M}; // Shape (k, n)
    outShape = {M, M};   // Shape (m, n)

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
    auto ret = CreateAclTensor(selfHostData, selfShape, selfDeviceAddr, ACL_FLOAT, self);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(otherHostData, otherShape, otherDeviceAddr, ACL_FLOAT, other);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(outHostData, outShape, outDeviceAddr, ACL_FLOAT, out);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    LOG_PRINT("MatMul data preparation completed\n");
    return 0;
}

// 分离数据准备和执行
int HighLoadMatMulTest(int32_t deviceId, aclrtStream stream, 
                       void* selfDeviceAddr, void* otherDeviceAddr, void* outDeviceAddr,
                       aclTensor* self, aclTensor* other, aclTensor* out,
                       int iterations = 100) {
    LOG_PRINT("Starting high load MatMul test with %d iterations...\n", iterations);
    
    // 记录开始时间
    auto startTime = std::chrono::high_resolution_clock::now();
    
    LOG_PRINT("Starting %d iterations of MatMul operations...\n", iterations);
    
    // 执行多次矩阵乘法以产生持续高负载
    for (int iter = 0; iter < iterations; iter++) {
        uint64_t workspaceSize = 0;
        aclOpExecutor* executor;
        int8_t cubeMathType = 0;
        
        // 调用aclnnMatMul第一段接口
        auto ret = aclnnMatmulGetWorkspaceSize(self, other, out, cubeMathType, &workspaceSize, &executor);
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
    
    LOG_PRINT("High load test completed! Time taken: %ld ms\n", duration.count());
    LOG_PRINT("Average time per iteration: %.2f ms\n", static_cast<double>(duration.count()) / iterations);

    return 0;
}

// 设置资源限制功能 -
int SetResourceLimit(int32_t deviceId, bool enableLimit, uint32_t cubeLimit = 10, uint32_t vectorLimit = 10) {
    LOG_PRINT("=== Setting Resource Limit (Limit %s) ===\n", enableLimit ? "ENABLED" : "DISABLED");
    
    if (enableLimit) {
        LOG_PRINT("Setting resource limits - Cube Core: %u, Vector Core: %u\n", cubeLimit, vectorLimit);
        
        // 设置Cube Core资源限制
        if (cubeLimit > 0) {
            auto ret = aclrtSetDeviceResLimit(deviceId, ACL_RT_DEV_RES_CUBE_CORE, cubeLimit);
            CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDeviceResLimit for CUBE_CORE failed. ERROR: %d\n", ret); return ret);
        }
        
        // 设置Vector Core资源限制
        if (vectorLimit > 0) {
            auto ret = aclrtSetDeviceResLimit(deviceId, ACL_RT_DEV_RES_VECTOR_CORE, vectorLimit);
            CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDeviceResLimit for VECTOR_CORE failed. ERROR: %d\n", ret); return ret);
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

// 清理资源函数
void CleanupMatMulData(void* selfDeviceAddr, void* otherDeviceAddr, void* outDeviceAddr,
                       aclTensor* self, aclTensor* other, aclTensor* out) {
    if (self) aclDestroyTensor(self);
    if (other) aclDestroyTensor(other);
    if (out) aclDestroyTensor(out);
    if (selfDeviceAddr) aclrtFree(selfDeviceAddr);
    if (otherDeviceAddr) aclrtFree(otherDeviceAddr);
    if (outDeviceAddr) aclrtFree(outDeviceAddr);
}

// 单个实验测试函数 - 关键改进
int RunExperiment(int32_t deviceId, aclrtStream stream, const std::string& experimentName, 
                  bool enableLimit, uint32_t cubeLimit = 10, uint32_t vectorLimit = 10, int iterations = 50) {
    LOG_PRINT("\n=== %s ===\n", experimentName.c_str());
    
    // 步骤1: 设置资源限制（必须在准备数据之前）
    auto ret = SetResourceLimit(deviceId, enableLimit, cubeLimit, vectorLimit);
    CHECK_RET(ret == 0, return ret);
    
    // 步骤2: 准备MatMul数据和tensors（在资源限制设置之后）
    void* selfDeviceAddr = nullptr;
    void* otherDeviceAddr = nullptr; 
    void* outDeviceAddr = nullptr;
    aclTensor* self = nullptr;
    aclTensor* other = nullptr;
    aclTensor* out = nullptr;
    std::vector<int64_t> selfShape, otherShape, outShape;
    
    ret = PrepareMatMulData(deviceId, stream, &selfDeviceAddr, &otherDeviceAddr, &outDeviceAddr,
                           &self, &other, &out, selfShape, otherShape, outShape);
    CHECK_RET(ret == 0, CleanupMatMulData(selfDeviceAddr, otherDeviceAddr, outDeviceAddr, self, other, out); return ret);
    
    // 步骤3: 执行高负载测试（此时资源限制已生效）
    ret = HighLoadMatMulTest(deviceId, stream, selfDeviceAddr, otherDeviceAddr, outDeviceAddr,
                            self, other, out, iterations);
    
    // 步骤4: 清理资源
    CleanupMatMulData(selfDeviceAddr, otherDeviceAddr, outDeviceAddr, self, other, out);
    
    CHECK_RET(ret == 0, return ret);
    return 0;
}

// 并行测试功能 - 用于验证空分复用
void RunParallelTest() {
    LOG_PRINT("=== Starting Parallel Resource Sharing Test ===\n");
    LOG_PRINT("This process will run with limited resources to test space division multiplexing\n");
    
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    if (ret != 0) {
        LOG_PRINT("Init acl failed. ERROR: %d\n", ret);
        return;
    }
    
    // 设置资源限制（例如各占一半资源）
    uint32_t cubeLimit = 10;    // 假设总共20个cube core，这里用10个
    uint32_t vectorLimit = 20;  // 假设总共20个vector core，这里用10个
    
    ret = RunExperiment(deviceId, stream, "Parallel Test with Resource Limit", 
                       true, cubeLimit, vectorLimit, 100);
    
    // 清理资源
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    
    if (ret == 0) {
        LOG_PRINT("Parallel test completed successfully!\n");
    } else {
        LOG_PRINT("Parallel test failed with error: %d\n", ret);
    }
}

int main(int argc, char* argv[]) {
    // 通过命令行参数区分不同的进程
    if (argc > 1) {
        processName = std::string(argv[1]);
        
        // 如果参数是 "parallel"，则运行并行测试
        if (processName == "parallel") {
            RunParallelTest();
            return 0;
        }

        // 基准测试模式 - 为脚本提供专用接口
        if (processName == "baseline") {
            LOG_PRINT("=== Baseline Test Mode ===\n");
            
            int32_t deviceId = 0;
            aclrtStream stream;
            auto ret = Init(deviceId, &stream);
            CHECK_RET(ret == 0, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);
            
            // 只运行基准测试
            ret = RunExperiment(deviceId, stream, "Baseline Test (No Resource Limit)", 
                               false, 0, 0, 100);  // 增加到100次迭代获得更准确的数据
            
            // 清理并退出
            aclrtDestroyStream(stream);
            aclrtResetDevice(deviceId);
            aclFinalize();
            return ret;
        }


        else if (processName == "single_limited_25") {
            LOG_PRINT("=== Single Process Limited Test Mode(25per) ===\n");

            int32_t deviceId = 0;
            aclrtStream stream;
            auto ret = Init(deviceId, &stream);
            CHECK_RET(ret == 0, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);


            ret = RunExperiment(deviceId, stream, "Single Process 25% Resource Test",
                               true, 8, 10, 100);  // 100次迭代

            // 清理并退出
            aclrtDestroyStream(stream);
            aclrtResetDevice(deviceId);
            aclFinalize();
            return ret;
        }        



        // 单进程限制50%测试模式
        else if (processName == "single_limited") {
            LOG_PRINT("=== Single Process Limited Test Mode(50per) ===\n");
            
            int32_t deviceId = 0;
            aclrtStream stream;
            auto ret = Init(deviceId, &stream);
            CHECK_RET(ret == 0, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);
            

            ret = RunExperiment(deviceId, stream, "Single Process 50% Resource Test", 
                               true, 10, 10, 100);  // 50%资源，100次迭代
            
            // 清理并退出
            aclrtDestroyStream(stream);
            aclrtResetDevice(deviceId);
            aclFinalize();
            return ret;
        }

        else if (processName == "single_limited_75") {
            LOG_PRINT("=== Single Process Limited Test Mode(75per) ===\n");

            int32_t deviceId = 0;
            aclrtStream stream;
            auto ret = Init(deviceId, &stream);
            CHECK_RET(ret == 0, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);


            ret = RunExperiment(deviceId, stream, "Single Process 75% Resource Test",
                               true, 15, 10, 100);  // 75%资源，100次迭代

            // 清理并退出
            aclrtDestroyStream(stream);
            aclrtResetDevice(deviceId);
            aclFinalize();
            return ret;
        }
        // 并行测试模式1
        else if (processName == "parallel_proc1") {
            LOG_PRINT("=== Parallel Process 1 ===\n");
            RunParallelTest();
            return 0;
        }
        
        // 并行测试模式2  
        else if (processName == "parallel_proc2") {
            LOG_PRINT("=== Parallel Process 2 ===\n");
            RunParallelTest();
            return 0;
        }
    }
    
  
}

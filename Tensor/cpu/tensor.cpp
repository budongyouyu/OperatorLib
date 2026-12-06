#ifndef TENSOR_CPP
#define TENSOR_CPP

#include "tensor.h"
#include <cmath>

//Tensor constructor
Tensor* tensor_create(int32_t* shape, int32_t ndim) {

    Tensor* tensor  = new Tensor;
    tensor->ndim    = ndim;
    tensor->shape   = new int32_t[tensor->ndim];
    tensor->stride  = new int32_t[tensor->ndim];
    
    // Calculate stride and allocate data
    int32_t total_size = 1;
    for (int32_t i = tensor->ndim - 1; i >= 0; --i) {
        tensor->shape[i] = shape[i];
        tensor->stride[i] = total_size;
        total_size *= shape[i];
    }
    
    tensor->data = new double[total_size];
    
    return tensor;
}

// Deep copy: allocate independent memory for shape, stride, data
Tensor* tensor_clone(const Tensor* src) {
    if (!src) return nullptr;

    Tensor* dst = new Tensor;
    dst->ndim = src->ndim;

    // 1. Copy shape
    dst->shape = new int32_t[dst->ndim];
    for (int32_t i = 0; i < dst->ndim; ++i)
        dst->shape[i] = src->shape[i];

    // 2. Copy stride
    dst->stride = new int32_t[dst->ndim];
    for (int32_t i = 0; i < dst->ndim; ++i)
        dst->stride[i] = src->stride[i];

    // 3. Compute total elements and copy data
    size_t total = 1;
    for (int32_t i = 0; i < dst->ndim; ++i)
        total *= (size_t)dst->shape[i];

    dst->data = new double[total];
    for (size_t i = 0; i < total; ++i)
        dst->data[i] = src->data[i];

    return dst;
}

//Tensor destructor
void tensor_free(Tensor* t) {
    if (!t) return;
    delete[] t->shape;
    delete[] t->stride;
    delete[] t->data;
    delete t;
}

/*
 * Normal Tensor Addition
 */

// Normal Tensor Addition
Tensor* tensor_add(const Tensor* a, const Tensor* b) {
    
    // Check if dimensions match
    if (a->ndim != b->ndim) {
        fprintf(stderr, "Error: Tensors must have the same number of dimensions for addition.\n");
        return nullptr;
    }

    // Check if shapes match
    for (int32_t i = 0; i < a->ndim; ++i) {
        if (a->shape[i] != b->shape[i]) {
            fprintf(stderr, "Error: Tensors must have the same shape for addition.\n");
            return nullptr;
        }
    }

    // Create a new tensor for the result
    Tensor* result = tensor_create(a->shape, a->ndim);

    // Compute total elements
    size_t total = 1;
    for (int32_t i = 0; i < a->ndim; ++i)
        total *= (size_t)a->shape[i];

    // Perform element-wise addition
    for (size_t i = 0; i < total; ++i) {
        result->data[i] = a->data[i] + b->data[i];
    }

    return result;
}

Tensor* tensor_broadcast_add(const Tensor* a, const Tensor* b) {
    if (!a || !b || !a->shape || !b->shape) return nullptr;

    // 1. 确定输出的维度数（取两者的最大值）
    int32_t nd = std::max(a->ndim, b->ndim);

    // 2. 动态分配临时数组用于推导输出形状和重映射的 stride
    int32_t* out_shape = new int32_t[nd];
    int32_t* strA      = new int32_t[nd];
    int32_t* strB      = new int32_t[nd];
    bool     is_valid  = true;

    // 3. 从右向左对齐，推导输出形状和各自的 stride
    for (int32_t i = 0; i < nd; ++i) {
        // 获取 a 和 b 对应维度的索引（如果维度不够，就返回 -1）
        int32_t ai = i - (nd - a->ndim);
        int32_t bi = i - (nd - b->ndim);

        // 取出该维度的大小（如果缺失，则视为 1）
        int32_t da = (ai >= 0) ? a->shape[ai] : 1;
        int32_t db = (bi >= 0) ? b->shape[bi] : 1;

        // 检查是否满足广播条件：相等，或者其中一个是 1
        if (da != db && da != 1 && db != 1) {
            is_valid = false;
            break;
        }

        // 输出形状取两者中的较大值
        out_shape[i] = (da > db) ? da : db;

        // 核心：推导对齐后的 stride
        // 如果是补充的维度，或该维度大小为 1 且发生广播，则 stride 为 0。
        // 否则使用它原有的 stride。
        if (ai >= 0 && da != 1) {
            strA[i] = a->stride[ai];
        } else {
            strA[i] = 0; 
        }

        if (bi >= 0 && db != 1) {
            strB[i] = b->stride[bi];
        } else {
            strB[i] = 0; 
        }
    }

    if (!is_valid) {
        delete[] out_shape;
        delete[] strA;
        delete[] strB;
        fprintf(stderr, "Error: Shapes are not broadcastable.\n");
        return nullptr;
    }

    // 4. 创建输出张量（使用标准的 tensor_create）
    Tensor* result = tensor_create(out_shape, nd);
    delete[] out_shape; // tensor_create 内部已经拷贝了 shape
    if (!result) {
        delete[] strA;
        delete[] strB;
        return nullptr;
    }

    // 5. 计算总元素数
    size_t total = 1;
    for (int32_t i = 0; i < nd; ++i) total *= (size_t)result->shape[i];

    // 6. 使用“里程表”遍历多维索引
    int32_t* idx = new int32_t[nd](); // 初始化为全 0
    size_t lin = 0;
    for (size_t cnt = 0; cnt < total; ++cnt) {
        size_t offA = 0, offB = 0;

        // 利用对齐后的 stride 点积，计算真实的物理偏移
        for (int32_t k = 0; k < nd; ++k) {
            offA += (size_t)idx[k] * strA[k];
            offB += (size_t)idx[k] * strB[k];
        }

        // 执行加法并存入 result 的连续内存中
        result->data[lin++] = a->data[offA] + b->data[offB];

        // 里程表式进位（从最后一维开始加）
        for (int32_t k = nd - 1; k >= 0; --k) {
            if (++idx[k] < result->shape[k]) break;
            idx[k] = 0; // 进位，当前维清零
        }
    }

    // 7. 清理临时内存
    delete[] idx;
    delete[] strA;
    delete[] strB;

    return result;
}

/*
 * Tensor utilities
 */

static size_t tensor_numel(const Tensor* t) {
    if (!t) return 0;

    size_t total = 1;
    for (int32_t i = 0; i < t->ndim; ++i)
        total *= (size_t)t->shape[i];

    return total;
}

// Recursively print one element/row/plane using the tensor's real strides.
static void tensor_print_recursive(const Tensor* t, int32_t dim, size_t offset) {
    if (dim == t->ndim - 1) {
        printf("[");
        for (int32_t i = 0; i < t->shape[dim]; ++i) {
            if (i > 0) printf(", ");
            printf("%g", t->data[offset + (size_t)i * t->stride[dim]]);
        }
        printf("]");
        return;
    }

    printf("[");
    for (int32_t i = 0; i < t->shape[dim]; ++i) {
        if (i > 0) printf(", ");
        tensor_print_recursive(t, dim + 1, offset + (size_t)i * t->stride[dim]);
    }
    printf("]");
}

// Print values for tensors with ndim <= 3. Higher-rank tensors are skipped
// with a warning on stderr, so the caller gets no tensor output.
void tensor_print(const char* name, const Tensor* t) {
    if (!t) {
        printf("%s: (null)\n", name ? name : "tensor");
        return;
    }

    if (t->ndim > 3) {
        fprintf(stderr,
                "Warning: tensor_print only supports ndim <= 3 (got %d); nothing printed.\n",
                t->ndim);
        return;
    }

    printf("%s = ", name ? name : "tensor");

    if (t->ndim == 0) {
        printf("%g", t->data[0]);
    } else {
        tensor_print_recursive(t, 0, 0);
    }

    printf("\n");
}

// Print the Tensor struct metadata (shape/stride/data pointer/numel).
void tensor_print_info(const char* name, const Tensor* t) {
    if (!t) {
        printf("%s: (null)\n", name ? name : "tensor");
        return;
    }

    printf("%s info:\n", name ? name : "tensor");
    printf("  ndim   = %d\n", t->ndim);

    printf("  shape  = [");
    for (int32_t i = 0; i < t->ndim; ++i) {
        printf("%d", t->shape[i]);
        if (i + 1 < t->ndim) printf(", ");
    }
    printf("]\n");

    printf("  stride = [");
    for (int32_t i = 0; i < t->ndim; ++i) {
        printf("%d", t->stride[i]);
        if (i + 1 < t->ndim) printf(", ");
    }
    printf("]\n");

    printf("  data   = %p\n", (void*)t->data);
    printf("  numel  = %zu\n", tensor_numel(t));
}

// Element-wise scalar multiplication: result = a * scalar.
Tensor* tensor_scale(const Tensor* a, double scalar) {
    if (!a) {
        fprintf(stderr, "Error: tensor_scale received a null tensor.\n");
        return nullptr;
    }

    Tensor* result = tensor_create(a->shape, a->ndim);
    if (!result) {
        fprintf(stderr, "Error: failed to allocate tensor for tensor_scale.\n");
        return nullptr;
    }

    const size_t total = tensor_numel(a);
    for (size_t i = 0; i < total; ++i)
        result->data[i] = a->data[i] * scalar;

    return result;
}

static bool tensor_compare_recursive(const Tensor* a, const Tensor* b,
                                     int32_t dim, size_t off_a, size_t off_b,
                                     double tolerance) {
    if (dim == a->ndim) {
        return std::fabs(a->data[off_a] - b->data[off_b]) <= tolerance;
    }

    for (int32_t i = 0; i < a->shape[dim]; ++i) {
        if (!tensor_compare_recursive(a, b, dim + 1,
                                      off_a + (size_t)i * a->stride[dim],
                                      off_b + (size_t)i * b->stride[dim],
                                      tolerance)) {
            return false;
        }
    }
    return true;
}

// Compare shape and logical elements. Strides may differ as long as the
// logical layouts are equivalent. `tolerance` is an absolute tolerance.
bool tensor_compare(const Tensor* a, const Tensor* b, double tolerance) {
    if (a == b) return true;
    if (!a || !b) return false;
    if (a->ndim != b->ndim) return false;

    for (int32_t i = 0; i < a->ndim; ++i) {
        if (a->shape[i] != b->shape[i])
            return false;
    }

    const double tol = (tolerance < 0.0) ? -tolerance : tolerance;
    return tensor_compare_recursive(a, b, 0, 0, 0, tol);
}

#endif
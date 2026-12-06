#include <cstdio>
#include <cstring>
#include <cassert>
#include "tensor.h"   // 你的结构体文件（原 TENSOR_CPP.txt）

// ---------- 打印张量 ----------
void print_tensor(const char* name, const Tensor* t) {
    if (!t) { printf("%s: (null)\n", name); return; }

    printf("%s: ndim=%d\n", name, t->ndim);

    printf("  shape  = [");
    for (int i = 0; i < t->ndim; ++i) {
        printf("%d", t->shape[i]);
        if (i + 1 < t->ndim) printf(", ");
    }
    printf("]\n");

    printf("  stride = [");
    for (int i = 0; i < t->ndim; ++i) {
        printf("%d", t->stride[i]);
        if (i + 1 < t->ndim) printf(", ");
    }
    printf("]\n");

    size_t total = 1;
    for (int i = 0; i < t->ndim; ++i) total *= (size_t)t->shape[i];

    printf("  data   = [");
    for (size_t i = 0; i < total; ++i) {
        printf("%g", t->data[i]);
        if (i + 1 < total) printf(", ");
    }
    printf("]\n");
}

int main() {
    // ========== 测试 1：创建 + 打印 ==========
    printf("========== Test 1: create & print ==========\n");

    int32_t shape[3] = {3,3,4};
    Tensor* A = tensor_create(shape, 3);

    // 填数据：A[i] = i
    size_t n = 1;
    for (int i = 0; i < A->ndim; ++i) n *= (size_t)A->shape[i];
    for (size_t i = 0; i < n; ++i) A->data[i] = (double)i;

    print_tensor("A", A);
    // 期望 shape=[2,3,4], stride=[12,4,1], data=[0,1,...,23]

    // ========== 测试 2：同形状加法 ==========
    printf("\n========== Test 2: tensor_add (same shape) ==========\n");

    Tensor* B = tensor_create(shape, 3);
    for (size_t i = 0; i < n; ++i) B->data[i] = 100.0 + (double)i;

    print_tensor("B", B);

    Tensor* C = tensor_add(A, B);
    print_tensor("C = A + B", C);
    // 期望 data = [100, 102, 104, ...]

    // ========== 测试 3：广播加法 ==========
    printf("\n========== Test 3: tensor_broadcast_add ==========\n");

    // B 的 shape 是 [2,3,4]，A 也是 [2,3,4]
    // 先做一个真正的广播例子：A [2,3,4] + v [4]
    int32_t shape_v[1] = {4};
    Tensor* v = tensor_create(shape_v, 1);
    for (int i = 0; i < 4; ++i) v->data[i] = 1000.0 * (i + 1);
    print_tensor("v", v);

    Tensor* D = tensor_broadcast_add(A, v);
    print_tensor("D = broadcast_add(A, v)", D);
    // 期望 shape=[2,3,4]，data[k] = A[k] + v[k % 4]
    // 即 [1000, 1001, 1002, 1003, 1004, ...]

    // ========== 释放 ==========
    tensor_free(A);
    tensor_free(B);
    tensor_free(v);
    if (C) tensor_free(C);
    if (D) tensor_free(D);

    printf("\nAll tests done.\n");
    return 0;
}
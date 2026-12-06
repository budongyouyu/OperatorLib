#include <cstdio>
#include <cstring>
#include <cassert>
#include "tensor.h"

int main() {
    // ========== 测试 1：创建 + 信息打印 + 3D 打印 ==========
    printf("========== Test 1: create, info & print ==========\n");

    int32_t shape[3] = {3, 3, 4};
    Tensor* A = tensor_create(shape, 3);

    // 填数据：A[i] = i
    size_t n = 1;
    for (int i = 0; i < A->ndim; ++i) n *= (size_t)A->shape[i];
    for (size_t i = 0; i < n; ++i) A->data[i] = (double)i;

    tensor_print_info("A", A);
    tensor_print("A", A);
    // 期望 shape=[3,3,4], stride=[12,4,1], data=[0,1,...,35]

    // ========== 测试 2：同形状加法 ==========
    printf("\n========== Test 2: tensor_add (same shape) ==========\n");

    Tensor* B = tensor_create(shape, 3);
    for (size_t i = 0; i < n; ++i) B->data[i] = 100.0 + (double)i;

    tensor_print("B", B);

    Tensor* C = tensor_add(A, B);
    tensor_print("C = A + B", C);
    assert(C != nullptr);
    for (size_t i = 0; i < n; ++i) {
        assert(C->data[i] == A->data[i] + B->data[i]);
    }

    // ========== 测试 3：广播加法 ==========
    printf("\n========== Test 3: tensor_broadcast_add ==========\n");

    // A [3,3,4] + v [4]
    int32_t shape_v[1] = {4};
    Tensor* v = tensor_create(shape_v, 1);
    for (int i = 0; i < 4; ++i) v->data[i] = 1000.0 * (i + 1);

    tensor_print("v", v);

    Tensor* D = tensor_broadcast_add(A, v);
    tensor_print("D = broadcast_add(A, v)", D);
    assert(D != nullptr);
    for (size_t i = 0; i < n; ++i) {
        assert(D->data[i] == A->data[i] + v->data[i % 4]);
    }

    // ========== 测试 4：张量放缩乘法 ==========
    printf("\n========== Test 4: tensor_scale ==========\n");

    Tensor* S = tensor_scale(A, 2.5);
    tensor_print("S = A * 2.5", S);
    assert(S != nullptr);
    for (size_t i = 0; i < n; ++i) {
        assert(S->data[i] == A->data[i] * 2.5);
    }

    Tensor* Z = tensor_scale(A, 0.0);
    tensor_print("Z = A * 0.0", Z);
    assert(Z != nullptr);
    for (size_t i = 0; i < n; ++i) {
        assert(Z->data[i] == 0.0);
    }

    // ========== 测试 5：1D / 2D / 0D 打印 ==========
    printf("\n========== Test 5: print 0D/1D/2D ==========\n");

    int32_t shape_2d[2] = {2, 3};
    Tensor* M = tensor_create(shape_2d, 2);
    for (size_t i = 0; i < 6; ++i) M->data[i] = (double)(i + 1);
    tensor_print_info("M", M);
    tensor_print("M", M);

    Tensor* scalar = tensor_create(nullptr, 0);
    scalar->data[0] = 42.0;
    tensor_print_info("scalar", scalar);
    tensor_print("scalar", scalar);

    // ========== 测试 6：超过 3 维只警告、不打印 ==========
    printf("\n========== Test 6: rank-4 print (warning, no tensor output) ==========\n");

    int32_t shape_4d[4] = {2, 2, 2, 2};
    Tensor* T4 = tensor_create(shape_4d, 4);
    for (size_t i = 0; i < 16; ++i) T4->data[i] = (double)i;

    tensor_print_info("T4", T4);
    tensor_print("T4", T4);   // 预期：stderr 警告，stdout 不输出张量内容

    // ========== 释放 ==========
    tensor_free(A);
    tensor_free(B);
    tensor_free(v);
    tensor_free(S);
    tensor_free(Z);
    tensor_free(M);
    tensor_free(scalar);
    tensor_free(T4);
    if (C) tensor_free(C);
    if (D) tensor_free(D);

    printf("\nAll tests done.\n");
    return 0;
}

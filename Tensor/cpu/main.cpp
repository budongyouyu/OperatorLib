#include <cstdio>
#include <cstring>
#include <cassert>
#include "tensor.h"

// Check a 3D tensor A + a 3D-shaped broadcast operand X (1D vector or matrix
// expressed with singleton dimensions). The output must have A's shape.
static void check_broadcast_3d(const Tensor* A, const Tensor* X, const char* label) {
    assert(A != nullptr && X != nullptr);
    assert(A->ndim == 3 && X->ndim == 3);

    Tensor* R = tensor_broadcast_add(A, X);
    assert(R != nullptr);
    assert(R->ndim == A->ndim);
    for (int32_t k = 0; k < A->ndim; ++k)
        assert(R->shape[k] == A->shape[k]);

    for (int32_t i0 = 0; i0 < A->shape[0]; ++i0) {
        for (int32_t i1 = 0; i1 < A->shape[1]; ++i1) {
            for (int32_t i2 = 0; i2 < A->shape[2]; ++i2) {
                const int32_t idx[3] = {i0, i1, i2};
                size_t xoff = 0;
                for (int32_t k = 0; k < 3; ++k) {
                    if (X->shape[k] != 1)
                        xoff += (size_t)idx[k] * X->stride[k];
                }

                const size_t lin = ((size_t)i0 * A->shape[1] + i1) * A->shape[2] + i2;
                assert(R->data[lin] == A->data[lin] + X->data[xoff]);
            }
        }
    }

    printf("%s: broadcast add ok\n", label);
    tensor_free(R);
}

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

    // ========== 测试 3b：任意方向向量/矩阵 + 3D 张量 ==========
    printf("\n========== Test 3b: broadcast vectors/matrices along axes ==========\n");
    {
        // 沿第 0 维广播的“向量”：shape [3,1,1]
        int32_t sh_v0[3] = {3, 1, 1};
        Tensor* v0 = tensor_create(sh_v0, 3);
        for (int i = 0; i < 3; ++i) v0->data[i] = 1000.0 + i;
        tensor_print_info("v0 [3,1,1]", v0);
        tensor_print("v0", v0);
        check_broadcast_3d(A, v0, "A + v0 [3,1,1]");

        // 沿第 1 维广播的“向量”：shape [1,3,1]
        int32_t sh_v1[3] = {1, 3, 1};
        Tensor* v1 = tensor_create(sh_v1, 3);
        for (int i = 0; i < 3; ++i) v1->data[i] = 2000.0 + i;
        tensor_print_info("v1 [1,3,1]", v1);
        tensor_print("v1", v1);
        check_broadcast_3d(A, v1, "A + v1 [1,3,1]");

        // 沿第 2 维广播的“向量”：shape [1,1,4]
        int32_t sh_v2[3] = {1, 1, 4};
        Tensor* v2 = tensor_create(sh_v2, 3);
        for (int i = 0; i < 4; ++i) v2->data[i] = 3000.0 + i;
        tensor_print_info("v2 [1,1,4]", v2);
        tensor_print("v2", v2);
        check_broadcast_3d(A, v2, "A + v2 [1,1,4]");

        // 矩阵沿第 0 维广播：shape [1,3,4]
        int32_t sh_m0[3] = {1, 3, 4};
        Tensor* m0 = tensor_create(sh_m0, 3);
        for (int i = 0; i < 12; ++i) m0->data[i] = 4000.0 + i;
        tensor_print_info("m0 [1,3,4]", m0);
        tensor_print("m0", m0);
        check_broadcast_3d(A, m0, "A + m0 [1,3,4]");

        // 矩阵沿第 1 维广播：shape [3,1,4]
        int32_t sh_m1[3] = {3, 1, 4};
        Tensor* m1 = tensor_create(sh_m1, 3);
        for (int i = 0; i < 12; ++i) m1->data[i] = 5000.0 + i;
        tensor_print_info("m1 [3,1,4]", m1);
        tensor_print("m1", m1);
        check_broadcast_3d(A, m1, "A + m1 [3,1,4]");

        // 矩阵沿第 2 维广播：shape [3,3,1]
        int32_t sh_m2[3] = {3, 3, 1};
        Tensor* m2 = tensor_create(sh_m2, 3);
        for (int i = 0; i < 9; ++i) m2->data[i] = 6000.0 + i;
        tensor_print_info("m2 [3,3,1]", m2);
        tensor_print("m2", m2);
        check_broadcast_3d(A, m2, "A + m2 [3,3,1]");

        tensor_free(v0);
        tensor_free(v1);
        tensor_free(v2);
        tensor_free(m0);
        tensor_free(m1);
        tensor_free(m2);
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

    // ========== 测试 6：张量比较 ==========
    printf("\n========== Test 6: tensor_compare ==========\n");

    Tensor* A_clone = tensor_clone(A);
    assert(A_clone != nullptr);
    assert(tensor_compare(A, A_clone));          // 相同形状 + 相同数据
    assert(tensor_compare(A, A));                // 自比较
    assert(!tensor_compare(A, B));               // 数据不同
    assert(!tensor_compare(A, M));               // 形状不同

    A_clone->data[0] += 0.001;
    assert(!tensor_compare(A, A_clone));         // 精确比较应为 false
    assert(tensor_compare(A, A_clone, 0.01));    // 容差内应为 true

    assert(!tensor_compare(A, nullptr));
    assert(tensor_compare(nullptr, nullptr));

    printf("tensor_compare: exact/tolerance/shape/null checks ok\n");
    tensor_free(A_clone);

    // ========== 测试 7：超过 3 维只警告、不打印 ==========
    printf("\n========== Test 7: rank-4 print (warning, no tensor output) ==========\n");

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

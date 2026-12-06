#pragma once
#include <cstdint>
#include <algorithm>
#include <cstdio>

// Tensor structure
struct Tensor {
    int32_t     ndim    ;                 
    int32_t*    shape   ;
    int32_t*    stride  ;
    double *    data    ;
};

// Tensor Base function declaration
Tensor* tensor_create(int32_t* shape, int32_t ndim) ;
Tensor* tensor_clone(const Tensor* src) ;
void    tensor_free(Tensor* t) ;

// Tensor addition function declaration
Tensor* tensor_add(const Tensor* a, const Tensor* b);
Tensor* tensor_broadcast_add(const Tensor* a, const Tensor* b);

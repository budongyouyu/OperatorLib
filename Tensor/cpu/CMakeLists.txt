cmake_minimum_required(VERSION 3.15)
project(TensorProject LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)

# 直接写当前目录下的源文件
add_executable(tensor_test
    main.cpp
    tensor.cpp
)

# 当前目录已经默认包含，其实这行可以省略，但写上更严谨
target_include_directories(tensor_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
cmake_minimum_required(VERSION 3.5)
project(yolo_c_accelerator)

add_library(accelerator STATIC
    ../accelerator.c
)

target_include_directories(accelerator PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
)

# Consumer can link accelerator with other engine objects

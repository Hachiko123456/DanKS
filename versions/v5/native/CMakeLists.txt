# Optional auxiliary CMake build for DanKS v5.0 C++20 native engine.
# Primary zero-CMake build entry point is versions/v5/native/build_native.py.
cmake_minimum_required(VERSION 3.18)
project(danks_v5_native LANGUAGES CXX)

if(CMAKE_BINARY_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    message(FATAL_ERROR "In-source builds are forbidden; configure with -B <repo_root>/build/native_v5.")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(DANKS_V5_BUILD_PYTHON "Build _danks_v5_cpp pybind11 extension module" ON)
option(DANKS_V5_BUILD_TESTS "Build standalone C++ unit and stress tests" ON)
set(DANKS_V5_SANITIZE "NONE" CACHE STRING "Sanitizer mode: NONE, ASAN, or TSAN")

find_package(Threads REQUIRED)

file(GLOB DANKS_V5_ALL_SRC CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp")
set(DANKS_V5_CORE_SRC ${DANKS_V5_ALL_SRC})
list(FILTER DANKS_V5_CORE_SRC EXCLUDE REGEX ".*/bindings\\.cpp$")

add_library(danks_v5_core STATIC ${DANKS_V5_CORE_SRC})
target_include_directories(danks_v5_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(danks_v5_core PUBLIC Threads::Threads)
set_target_properties(danks_v5_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

set(DANKS_V5_USE_IPO OFF)

if(MSVC)
    target_compile_options(danks_v5_core PUBLIC /O2 /Oi /Ot /arch:AVX2 /EHsc /W3 /DNDEBUG)
else()
    if(DANKS_V5_SANITIZE STREQUAL "ASAN")
        target_compile_options(danks_v5_core PUBLIC -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -Wall -Wextra)
        target_link_options(danks_v5_core PUBLIC -fsanitize=address,undefined)
    elseif(DANKS_V5_SANITIZE STREQUAL "TSAN")
        target_compile_options(danks_v5_core PUBLIC -O1 -g -fno-omit-frame-pointer -fsanitize=thread -Wall -Wextra)
        target_link_options(danks_v5_core PUBLIC -fsanitize=thread)
    else()
        target_compile_options(danks_v5_core PUBLIC -O3 -fno-math-errno -DNDEBUG -Wall -Wextra)
        if(MINGW)
            target_compile_options(danks_v5_core PUBLIC -march=native)
        else()
            string(TOLOWER "${CMAKE_SYSTEM_PROCESSOR}" _DANKS_PROC_LOWER)
            if(_DANKS_PROC_LOWER MATCHES "^(x86_64|amd64)$")
                target_compile_options(danks_v5_core PUBLIC -march=x86-64-v3)
            endif()
            include(CheckIPOSupported)
            check_ipo_supported(RESULT _DANKS_IPO_OK OUTPUT _DANKS_IPO_ERR)
            if(_DANKS_IPO_OK)
                set(DANKS_V5_USE_IPO ON)
                set_property(TARGET danks_v5_core PROPERTY INTERPROCEDURAL_OPTIMIZATION TRUE)
            else()
                message(STATUS "IPO/LTO not supported: ${_DANKS_IPO_ERR}")
            endif()
        endif()
    endif()
endif()

if(DANKS_V5_BUILD_PYTHON AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/bindings.cpp")
    find_package(Python3 COMPONENTS Interpreter Development.Module REQUIRED)
    find_package(pybind11 CONFIG QUIET)
    if(NOT pybind11_FOUND)
        execute_process(
            COMMAND "${Python3_EXECUTABLE}" -c "import pybind11; print(pybind11.get_cmake_dir())"
            OUTPUT_VARIABLE _PYBIND11_CMAKE_DIR
            OUTPUT_STRIP_TRAILING_WHITESPACE
            RESULT_VARIABLE _PYBIND11_CMAKE_RES
        )
        if(_PYBIND11_CMAKE_RES EQUAL 0 AND _PYBIND11_CMAKE_DIR)
            find_package(pybind11 CONFIG REQUIRED PATHS "${_PYBIND11_CMAKE_DIR}")
        else()
            find_package(pybind11 CONFIG REQUIRED)
        endif()
    endif()

    pybind11_add_module(_danks_v5_cpp MODULE "${CMAKE_CURRENT_SOURCE_DIR}/src/bindings.cpp")
    target_link_libraries(_danks_v5_cpp PRIVATE danks_v5_core)
    set_target_properties(_danks_v5_cpp PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    )
    if(DANKS_V5_USE_IPO)
        set_property(TARGET _danks_v5_cpp PROPERTY INTERPROCEDURAL_OPTIMIZATION TRUE)
    endif()

    if(MINGW)
        target_link_options(_danks_v5_cpp PRIVATE
            -static-libgcc
            -static-libstdc++
            -Wl,-Bstatic,--whole-archive
            -lwinpthread
            -Wl,--no-whole-archive,-Bdynamic
        )
    endif()
endif()

if(DANKS_V5_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests_cpp")
    enable_testing()
    file(GLOB DANKS_V5_TEST_SRCS CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests_cpp/*.cpp")
    foreach(TEST_SRC ${DANKS_V5_TEST_SRCS})
        get_filename_component(TEST_NAME "${TEST_SRC}" NAME_WE)
        add_executable(${TEST_NAME} "${TEST_SRC}")
        target_link_libraries(${TEST_NAME} PRIVATE danks_v5_core)
        set_target_properties(${TEST_NAME} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
        if(DANKS_V5_USE_IPO)
            set_property(TARGET ${TEST_NAME} PROPERTY INTERPROCEDURAL_OPTIMIZATION TRUE)
        endif()
        if(MINGW)
            target_link_options(${TEST_NAME} PRIVATE
                -static
                -Wl,--whole-archive
                -lwinpthread
                -Wl,--no-whole-archive
            )
        endif()
        add_test(NAME ${TEST_NAME} COMMAND ${TEST_NAME})
    endforeach()
endif()

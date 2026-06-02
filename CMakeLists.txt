cmake_minimum_required(VERSION 3.20)
project(FFT_Parallel LANGUAGES CXX)

# Устанавливка стандарта C++ глобально
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenMP REQUIRED)
find_package(MPI REQUIRED)

# Подключение заголовков
include_directories(${PROJECT_SOURCE_DIR}/include)

# Библиотека утилит
add_subdirectory(src/utils)

# Версии алгоритма
add_subdirectory(src/sequential)
add_subdirectory(src/openmp)
add_subdirectory(src/mpi)
add_subdirectory(src/hybrid)

# FFTW benchmark
find_package(PkgConfig QUIET)
if(PKG_CONFIG_FOUND)
    pkg_check_modules(FFTW3 fftw3)
endif()
add_executable(fftw_bench benchmarks/bench_fftw.cpp)
target_include_directories(fftw_bench PRIVATE ${PROJECT_SOURCE_DIR}/include)
if(FFTW3_FOUND)
    target_include_directories(fftw_bench PRIVATE ${FFTW3_INCLUDE_DIRS})
    target_link_libraries(fftw_bench ${FFTW3_LIBRARIES})
else()
    target_link_libraries(fftw_bench fftw3)
endif()
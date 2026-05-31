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
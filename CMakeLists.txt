cmake_minimum_required(VERSION 3.20)
project(FFT_Parallel LANGUAGES CXX)

# Устанавливка стандарта C++ глобально
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Подключение заголовков
include_directories(${PROJECT_SOURCE_DIR}/include)

# Последовательная версия
add_subdirectory(src/sequential)
# Статическая библиотека с последовательным БПФ
add_library(fft_sequential_lib STATIC
    fft_sequential.cpp
)
target_include_directories(fft_sequential_lib PUBLIC ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(fft_sequential_lib PUBLIC fft_utils)

# Исполняемый файл для тестов (main_sequential.cpp)
add_executable(sequential_fft main_sequential.cpp)
target_include_directories(sequential_fft PRIVATE ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(sequential_fft PRIVATE fft_sequential_lib fft_utils)
# Исходные файлы этой цели
set(SOURCES
    fft_sequential.cpp
    main.cpp
)

# Исполняемый файл
add_executable(sequential_fft
    fft_sequential.cpp
    main.cpp
)

# Подключаем заголовки (путь к include уже задан в корневом CMakeLists.txt)
target_include_directories(sequential_fft PRIVATE ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(sequential_fft PRIVATE fft_utils)
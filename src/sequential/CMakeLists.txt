# Исходные файлы этой цели
set(SOURCES
    fft_sequential.cpp
    fft_utils.cpp   # вспомогательные функции (общие для всех версий, позже можно выделить)
    main.cpp
)

# Исполняемый файл
add_executable(sequential_fft ${SOURCES})

# Подключаем заголовки (путь к include уже задан в корневом CMakeLists.txt)
target_include_directories(sequential_fft PRIVATE ${PROJECT_SOURCE_DIR}/include)
add_executable(openmp_fft
    fft_openmp.cpp
    main_openmp.cpp
)
target_include_directories(openmp_fft PRIVATE ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(openmp_fft PRIVATE fft_utils OpenMP::OpenMP_CXX)
add_executable(hybrid_fft
    fft_hybrid.cpp
    main_hybrid.cpp
)
target_include_directories(hybrid_fft PRIVATE ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(hybrid_fft PRIVATE fft_utils fft_sequential_lib MPI::MPI_CXX OpenMP::OpenMP_CXX)
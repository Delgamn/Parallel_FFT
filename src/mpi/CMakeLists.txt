# Основная цель mpi_fft без отладочного вывода
add_executable(mpi_fft
    fft_mpi.cpp
    main_mpi.cpp
)
target_include_directories(mpi_fft PRIVATE ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(mpi_fft PRIVATE fft_utils fft_sequential_lib MPI::MPI_CXX)

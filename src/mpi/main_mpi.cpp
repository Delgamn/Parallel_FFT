/**
 * @file main_mpi.cpp
 * @brief Тест MPI-БПФ (прямое) с аргументом размера.
 */

#include <iostream>
#include <cstdlib>
#include <vector>
#include <complex>
#include <mpi.h>
#include "fft_mpi.h"
#include "fft_utils.h"
#include <fft_sequential.h>

int main(int argc, char **argv)
{

    int N = (argc > 1) ? std::atoi(argv[1]) : (1 << 20);

    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (N % size != 0)
    {
        if (rank == 0)
            std::cerr << "N должно делиться на число процессов" << std::endl;
        MPI_Finalize();
        return 1;
    }

    int local_N = N / size;
    std::vector<std::complex<double>> local_data(local_N);
    std::vector<std::complex<double>> global_data;

    if (rank == 0)
    {
        global_data = generate_test_signal(N);
        bit_reverse(global_data.data(), N);
    }

    MPI_Scatter(global_data.data(), local_N, MPI_DOUBLE_COMPLEX,
                local_data.data(), local_N, MPI_DOUBLE_COMPLEX,
                0, MPI_COMM_WORLD);

    MPI_Barrier(MPI_COMM_WORLD);
    Timer t;
    fft_mpi(local_data.data(), local_N, N, MPI_COMM_WORLD, false);
    double elapsed = t.elapsed_ms();

    if (rank == 0)
        std::cout << "TIME: " << elapsed << " ms" << std::endl;

    MPI_Finalize();
    return 0;
}
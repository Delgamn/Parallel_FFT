/**
 * @file main_hybrid.cpp
 * @brief Тестирование гибридного БПФ через прямое + обратное преобразование.
 */

#include <iostream>
#include <vector>
#include <complex>
#include <mpi.h>
#include <omp.h>
#include "fft_hybrid.h"
#include "fft_utils.h"

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    const int N = 1 << 20; // 1M точек
    if (N % size != 0) {
        if (rank == 0) std::cerr << "Число процессов должно быть делителем N" << std::endl;
        MPI_Finalize();
        return 1;
    }

    int local_N = N / size;
    std::vector<std::complex<double>> local_data(local_N);
    std::vector<std::complex<double>> global_data, original_global;

    // Подготовка исходного сигнала на процессе 0
    if (rank == 0) {
        global_data = generate_test_signal(N);
        original_global = global_data;
        bit_reverse(global_data.data(), N);
    }

    MPI_Scatter(global_data.data(), local_N, MPI_DOUBLE_COMPLEX,
                local_data.data(), local_N, MPI_DOUBLE_COMPLEX,
                0, MPI_COMM_WORLD);

    // Прямое гибридное БПФ
    Timer t;
    fft_hybrid(local_data.data(), local_N, N, MPI_COMM_WORLD, false);
    double time_forward = t.elapsed_ms();

    // Сборка после прямого БПФ
    std::vector<std::complex<double>> gathered_forward;
    if (rank == 0) gathered_forward.resize(N);
    MPI_Gather(local_data.data(), local_N, MPI_DOUBLE_COMPLEX,
               gathered_forward.data(), local_N, MPI_DOUBLE_COMPLEX,
               0, MPI_COMM_WORLD);

    // Бит-реверс для подготовки к обратному БПФ
    if (rank == 0) bit_reverse(gathered_forward.data(), N);
    MPI_Scatter(gathered_forward.data(), local_N, MPI_DOUBLE_COMPLEX,
                local_data.data(), local_N, MPI_DOUBLE_COMPLEX,
                0, MPI_COMM_WORLD);

    // Обратное гибридное БПФ
    t.reset();
    fft_hybrid(local_data.data(), local_N, N, MPI_COMM_WORLD, true);
    double time_inverse = t.elapsed_ms();

    // Сборка финального результата
    std::vector<std::complex<double>> result;
    if (rank == 0) result.resize(N);
    MPI_Gather(local_data.data(), local_N, MPI_DOUBLE_COMPLEX,
               result.data(), local_N, MPI_DOUBLE_COMPLEX,
               0, MPI_COMM_WORLD);

    if (rank == 0) {
        // Вывод информации о потоках (только для справки)
        int max_threads = omp_get_max_threads();
        std::cout << "Гибридное БПФ (" << size << " MPI x " << max_threads << " OpenMP):\n";
        std::cout << "  Прямое: " << time_forward << " мс\n";
        std::cout << "  Обратное: " << time_inverse << " мс\n";

        if (compare_fft(original_global.data(), result.data(), N, 1e-6)) {
            std::cout << "Тест пройден: сигнал восстановлен.\n";
        } else {
            std::cout << "Ошибка!\n";
        }
    }

    MPI_Finalize();
    return 0;
}
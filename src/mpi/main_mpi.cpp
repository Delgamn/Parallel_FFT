/**
 * @file main_mpi.cpp
 * @brief Тест MPI-БПФ через прямое + обратное преобразование.
 *
 * Генерирует тестовый сигнал, распределяет его между процессами,
 * выполняет прямое MPI-БПФ, затем обратное MPI-БПФ,
 * собирает результат и сравнивает с исходным сигналом.
 */

#include <iostream>
#include <vector>
#include <complex>
#include <mpi.h>
#include "fft_mpi.h"
#include "fft_utils.h" // generate_test_signal, compare_fft, Timer, bit_reverse

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    const int N = 1 << 20; // 1M точек
    if (N % size != 0)
    {
        if (rank == 0)
            std::cerr << "Количество процессов должно быть делителем N" << std::endl;
        MPI_Finalize();
        return 1;
    }

    int local_N = N / size;
    std::vector<std::complex<double>> local_data(local_N);
    std::vector<std::complex<double>> global_data;     // только на процессе 0
    std::vector<std::complex<double>> original_global; // копия исходного (бит-реверсного) сигнала

    // Генерация и подготовка исходного сигнала (только процесс 0)
    if (rank == 0)
    {
        global_data = generate_test_signal(N);
        original_global = global_data;      // сохраняем для последующего сравнения
        bit_reverse(global_data.data(), N); // MPI-БПФ ожидает бит-реверсный порядок
    }

    // Распределяем исходный сигнал
    MPI_Scatter(global_data.data(), local_N, MPI_DOUBLE_COMPLEX,
                local_data.data(), local_N, MPI_DOUBLE_COMPLEX,
                0, MPI_COMM_WORLD);

    // ---------- Прямое MPI-БПФ ----------
    Timer t;
    fft_mpi(local_data.data(), local_N, N, MPI_COMM_WORLD, false);
    double time_forward = t.elapsed_ms();

    // Собираем результат прямого БПФ на процессе 0
    std::vector<std::complex<double>> gathered_forward;
    if (rank == 0)
        gathered_forward.resize(N);
    MPI_Gather(local_data.data(), local_N, MPI_DOUBLE_COMPLEX,
               gathered_forward.data(), local_N, MPI_DOUBLE_COMPLEX,
               0, MPI_COMM_WORLD);

    // Приводим данные к бит-реверсному порядку для обратного БПФ
    if (rank == 0)
        bit_reverse(gathered_forward.data(), N);

    // Распределяем подготовленный массив для обратного БПФ
    MPI_Scatter(gathered_forward.data(), local_N, MPI_DOUBLE_COMPLEX,
                local_data.data(), local_N, MPI_DOUBLE_COMPLEX,
                0, MPI_COMM_WORLD);

    // ---------- Обратное MPI-БПФ ----------
    t.reset();
    fft_mpi(local_data.data(), local_N, N, MPI_COMM_WORLD, true);
    double time_inverse = t.elapsed_ms();

    // Собираем финальный результат
    std::vector<std::complex<double>> result;
    if (rank == 0)
        result.resize(N);
    MPI_Gather(local_data.data(), local_N, MPI_DOUBLE_COMPLEX,
               result.data(), local_N, MPI_DOUBLE_COMPLEX,
               0, MPI_COMM_WORLD);

    // Проверка и вывод статистики (процесс 0)
    if (rank == 0)
    {
        std::cout << "Прямое MPI-БПФ (" << size << " проц.): " << time_forward << " мс\n";
        std::cout << "Обратное MPI-БПФ (" << size << " проц.): " << time_inverse << " мс\n";

        if (compare_fft(original_global.data(), result.data(), N, 1e-6))
            std::cout << "Тест пройден: прямое + обратное MPI-БПФ восстановили исходный сигнал.\n";
        else
            std::cout << "Ошибка: восстановленный сигнал не совпадает с исходным!\n";
    }

    MPI_Finalize();
    return 0;
}
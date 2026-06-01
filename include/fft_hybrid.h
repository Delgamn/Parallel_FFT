/**
 * @file fft_hybrid.h
 * @brief Заголовочный файл для гибридного БПФ (MPI + OpenMP).
 */

#ifndef FFT_HYBRID_H
#define FFT_HYBRID_H

#include <complex>
#include <mpi.h>

/**
 * @brief Выполняет одномерное БПФ на распределённом массиве с использованием MPI и OpenMP.
 *
 * Внутри каждого MPI-процесса локальные ярусы БПФ распараллеливаются через OpenMP.
 * Глобальные ярусы (межпроцессные обмены) выполняются последовательно в каждом процессе.
 *
 * @param local_data Указатель на локальный блок данных (размер local_N).
 * @param local_N Количество элементов на текущем процессе (N / P).
 * @param N Глобальный размер массива (степень двойки).
 * @param comm MPI-коммуникатор (обычно MPI_COMM_WORLD).
 * @param inverse Направление: false – прямое БПФ, true – обратное.
 */
void fft_hybrid(std::complex<double> *local_data, int local_N, int N, MPI_Comm comm, bool inverse);

/**
 * @brief Бит-реверсивная перестановка с обменами между MPI-процессами.
 *
 * @param local_data Локальный массив данных (in-place).
 * @param local_N    Количество элементов на процесс.
 * @param N          Глобальный размер данных (степень двойки).
 * @param comm       MPI-коммуникатор.
 */
static void bit_reverse_permutation_mpi(std::complex<double> *local_data,
                                        int local_N, int N,
                                        MPI_Comm comm);

/**
 * @brief Последовательное БПФ без бит-реверсивной перестановки.
 *
 * Используется как строительный блок внутри MPI-алгоритма.
 * in-place, N – степень двойки.
 */
static void local_fft_no_bit_reverse(std::complex<double> *data, int N, bool inverse);

/**
 * @brief Выполнение всех глобальных этапов "бабочки" между MPI-процессами.
 *
 * @param local_data Локальный массив данных (in-place).
 * @param local_N    Количество элементов на процесс.
 * @param N          Глобальный размер данных.
 * @param comm       MPI-коммуникатор.
 * @param inverse    Флаг обратного преобразования.
 */
static void global_butterfly_stages(std::complex<double> *local_data,
                                    int local_N, int N,
                                    MPI_Comm comm, bool inverse);

#endif
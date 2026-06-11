/**
 * @file fft_hybrid.cpp
 * @brief Реализация параллельного одномерного БПФ с MPI и OpenMP.
 */

#include "fft_hybrid.h"
#include "fft_utils.h"
#include <cmath>
#include <algorithm>
#include <vector>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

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
                                        MPI_Comm comm)
{
    int rank, P;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &P);

    std::vector<bool> flag(local_N, false); // Флаг для отслеживания уже переставленных элементов
    int log2N = static_cast<int>(std::log2(N));
    std::vector<std::complex<double>> data_bit_rev_buf(local_N);

    for (int i = 0; i < local_N; ++i)
    {
        if (flag[i])
            continue;

        int I = i + local_N * rank;
        int j = reverseBits(I, log2N);
        int partner = j / local_N;
        if (partner == rank)
        {
            // обмен внутри процесса
            data_bit_rev_buf[i] = local_data[j % local_N];
            data_bit_rev_buf[j % local_N] = local_data[i];
            flag[i] = true;
            flag[j % local_N] = true;
        }
        else
        {
            // обмен с другим процессом
            // отправляем свой элемент и локальный индекс j
            struct Exchange
            {
                std::complex<double> value;
                int index;
            };
            Exchange send = {local_data[i], j % local_N};
            Exchange recv;

            MPI_Sendrecv(&send, sizeof(Exchange), MPI_BYTE, partner, 0,
                         &recv, sizeof(Exchange), MPI_BYTE, partner, 0,
                         comm, MPI_STATUS_IGNORE);

            data_bit_rev_buf[recv.index] = recv.value;
            flag[i] = true;
        }
    }
    for (int i = 0; i < local_N; ++i)
        local_data[i] = data_bit_rev_buf[i];
}

/**
 * @brief Последовательное БПФ без бит-реверсивной перестановки.
 *
 * Используется как строительный блок внутри MPI-алгоритма.
 * in-place, N – степень двойки.
 */
static void local_fft_no_bit_reverse(std::complex<double> *data, int N, bool inverse)
{
    int sign = inverse ? 1 : -1;
    for (int len = 2; len <= N; len <<= 1)
    {
        double angle = 2.0 * M_PI / len * sign;
        std::complex<double> wlen(std::cos(angle), std::sin(angle));

        #pragma omp parallel for
        for (int i = 0; i < N; i += len)
        {
            std::complex<double> w(1.0, 0.0);
            for (int j = 0; j < len / 2; ++j)
            {
                std::complex<double> u = data[i + j];
                std::complex<double> v = data[i + j + len / 2] * w;
                data[i + j] = u + v;
                data[i + j + len / 2] = u - v;
                w *= wlen;
            }
        }
    }
}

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
                                    MPI_Comm comm, bool inverse)
{
    int rank, P;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &P);

    for (int len = local_N * 2, step = 0, count_w = 1; len <= N; len <<= 1)
    {
        int partner = rank ^ (1 << step++);

        // Знак экспоненты: -1 для прямого БПФ, +1 для обратного
        int sign = inverse ? 1 : -1;

        // Угол для поворотных коэффициентов текущего яруса
        double angle = 2.0 * M_PI / len * sign;

        // Основной поворотный множитель W_len = exp(-i * 2π/len)
        std::complex<double> wlen(std::cos(angle), std::sin(angle));

        // Временные буферы для приёма и передачи
        std::vector<std::complex<double>> send_buf(local_N);
        std::vector<std::complex<double>> recv_buf(local_N);

        #pragma omp parallel for
        for (int i = 0; i < local_N; ++i)
            send_buf[i] = local_data[i];

        if (rank > partner)
        {
            int s = (rank % count_w++) * local_N;
            std::complex<double> w(1.0);

            while (s--)
                w *= wlen;

            std::vector<std::complex<double>> twiddles(local_N);
            twiddles[0] = w;
            for (int i = 1; i < local_N; ++i)
                twiddles[i] = twiddles[i - 1] * wlen;

            #pragma omp parallel for
            for (int i = 0; i < local_N; ++i)
                send_buf[i] *= twiddles[i];
        }

        // Обмен данными с партнёром
        MPI_Sendrecv(send_buf.data(), local_N, MPI_DOUBLE_COMPLEX,
                     partner, 0,
                     recv_buf.data(), local_N, MPI_DOUBLE_COMPLEX,
                     partner, 0,
                     comm, MPI_STATUS_IGNORE);

        if (rank > partner)
            #pragma omp parallel for
            for (int i = 0; i < local_N; ++i)
                local_data[i] = recv_buf[i] - send_buf[i];
        else
            #pragma omp parallel for
            for (int i = 0; i < local_N; ++i)
                local_data[i] += recv_buf[i];
    }
}

void fft_hybrid(std::complex<double> *local_data, int local_N, int N, MPI_Comm comm, bool inverse)
{
    bit_reverse_permutation_mpi(local_data, local_N, N, comm);

    local_fft_no_bit_reverse(local_data, local_N, inverse);
    global_butterfly_stages(local_data, local_N, N, comm, inverse);

    if (inverse)
        #pragma omp parallel for
        for (int i = 0; i < local_N; ++i)
            local_data[i] /= static_cast<double>(N);
}
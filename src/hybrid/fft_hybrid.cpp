/**
 * @file fft_mpi.cpp
 * @brief Реализация параллельного одномерного БПФ с MPI.
 */

#include "fft_mpi.h"
#include "fft_utils.h"
#include <cmath>
#include <algorithm>
#include <vector>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/**
 * @brief Последовательное БПФ без бит-реверсивной перестановки.
 *
 * Используется как строительный блок внутри MPI-алгоритма.
 * in-place, N – степень двойки.
 */
static void local_fft_no_bit_reverse(std::complex<double> *data, int N, int &len, bool inverse)
{
    int sign = inverse ? 1 : -1;
    for (; len <= N; len <<= 1)
    {
        double angle = 2.0 * M_PI / len * sign;
        std::complex<double> wlen(std::cos(angle), std::sin(angle));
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

void fft_mpi(std::complex<double> *local_data, int local_N, int N, MPI_Comm comm, bool inverse)
{
    int rank, P;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &P);

    int len = 2;
    #pragma omp parallel for schedule(static)
    local_fft_no_bit_reverse(local_data, local_N, len, inverse);


    for (int step = 0, count_w = 1; len <= N; len <<= 1)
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

        for (int i = 0; i < local_N; ++i)
            send_buf[i] = local_data[i];

        if (rank > partner)
        {
            int s = rank % count_w++ * local_N;
            std::complex<double> w(1.0);

            while (s--)
                w *= wlen;

            for (int i = 0; i < local_N; ++i)
            {
                send_buf[i] *= w;
                w *= wlen;
            }
        }

        // Обмен данными с партнёром
        MPI_Status status;
        MPI_Sendrecv(send_buf.data(), local_N, MPI_DOUBLE_COMPLEX,
                     partner, 0,
                     recv_buf.data(), local_N, MPI_DOUBLE_COMPLEX,
                     partner, 0,
                     comm, &status);

        if (rank > partner)
            for (int i = 0; i < local_N; ++i)
                local_data[i] = recv_buf[i] - send_buf[i];
        else
            for (int i = 0; i < local_N; ++i)
                local_data[i] += recv_buf[i];
    }

    if (inverse)
    {
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < local_N; ++i)
        {
            local_data[i] /= static_cast<double>(N);
        }
    }
}
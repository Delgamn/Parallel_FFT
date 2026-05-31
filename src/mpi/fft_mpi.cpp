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

void fft_mpi(std::complex<double> *local_data, int local_N, int N, MPI_Comm comm, bool inverse)
{
    int rank, P;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &P);

    for (int len = 2, step = 0, count_w = 1; len <= N; len <<= 1)
    {
        int partner = rank;

        // Знак экспоненты: -1 для прямого БПФ, +1 для обратного
        int sign = inverse ? 1 : -1;

        // Угол для поворотных коэффициентов текущего яруса
        double angle = 2.0 * M_PI / len * sign;

        // Основной поворотный множитель W_len = exp(-i * 2π/len)
        std::complex<double> wlen(std::cos(angle), std::sin(angle));

        // Временные буферы для приёма и передачи
        std::vector<std::complex<double>> send_buf(local_N);
        std::vector<std::complex<double>> recv_buf(local_N);

        // Если len > local_N, то сравниваем партнёра. Если партнёр меньше чем ранк, то отправляем ему с коэфф. (partner < rank)
        if (len > local_N)
        {
            partner = rank ^ (1 << step++);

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
                    // Берём значения из local_data. Умножается на w только те, у которых rank > partner
                    send_buf[i] *= w;
                    w *= wlen;
                }
            }
        }
        else
            for (int i = 0; i < local_N; i += len)
            {

                std::complex<double> w(1.0, 0.0);
                for (int j = 0; j < len / 2; ++j)
                {
                    send_buf[i + j] = local_data[i + j];
                    send_buf[i + j + len / 2] = local_data[i + j + len / 2] * w;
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
        if (len > local_N)
        {
            if (rank > partner)
                for (int i = 0; i < local_N; ++i)
                    local_data[i] = recv_buf[i] - send_buf[i];
            else
                for (int i = 0; i < local_N; ++i)
                    local_data[i] += recv_buf[i];
        }
        else
            for (int i = 0; i < local_N; i += len)
                for (int j = 0; j < len / 2; ++j)
                {
                    local_data[i + j] = recv_buf[i + j] + recv_buf[i + j + len / 2];
                    local_data[i + j + len / 2] = recv_buf[i + j] - recv_buf[i + j + len / 2];
                }
    }

    if (inverse) {
        for (int i = 0; i < local_N; ++i) {
            local_data[i] /= static_cast<double>(N);
        }
    }
}
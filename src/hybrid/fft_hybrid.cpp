/**
 * @file fft_hybrid.cpp
 * @brief Реализация гибридного БПФ (MPI + OpenMP).
 */

#include "fft_hybrid.h"
#include "fft_utils.h"
#include <cmath>
#include <algorithm>
#include <vector>
#include <omp.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

void fft_hybrid(std::complex<double>* local_data, int local_N, int N, MPI_Comm comm, bool inverse)
{
    int rank, P;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &P);

    for (int len = 2, step = 0, count_w = 1; len <= N; len <<= 1)
    {
        int partner = rank;
        int sign = inverse ? 1 : -1;
        double angle = 2.0 * M_PI / len * sign;
        std::complex<double> wlen(std::cos(angle), std::sin(angle));

        std::vector<std::complex<double>> send_buf(local_N);
        std::vector<std::complex<double>> recv_buf(local_N);

        if (len > local_N)
        {
            // Глобальный ярус – обмен с партнёром (без OpenMP)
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
                    send_buf[i] *= w;
                    w *= wlen;
                }
            }
        }
        else
        {
            // Локальный ярус – бабочки внутри процесса, параллелим через OpenMP
            #pragma omp parallel for schedule(static)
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
        }

        // Обмен данными с партнёром (если глобальный ярус) или с самим собой (фиктивный)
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
        {
            // Локальный ярус – завершаем бабочки над принятыми (своими же) данными
            #pragma omp parallel for schedule(static)
            for (int i = 0; i < local_N; i += len)
                for (int j = 0; j < len / 2; ++j)
                {
                    local_data[i + j] = recv_buf[i + j] + recv_buf[i + j + len / 2];
                    local_data[i + j + len / 2] = recv_buf[i + j] - recv_buf[i + j + len / 2];
                }
        }
    }

    if (inverse) {
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < local_N; ++i) {
            local_data[i] /= static_cast<double>(N);
        }
    }
}
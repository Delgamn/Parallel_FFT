/**
 * @file fft_openmp.cpp
 * @brief Параллельная реализация БПФ с использованием OpenMP.
 */

#include <fft_utils.h>
#include <omp.h>
#include <cmath>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

// Минимальная длина блока (len), при которой ярус распараллеливается
static const int MIN_PARALLEL_LEN = 256;

/**
 * @brief Выполняет одномерное БПФ in-place с многопоточностью.
 *
 * Параллельная область создаётся один раз, внутри каждый ярус
 * распараллеливается через #pragma omp for.
 *
 * @param data Указатель на массив комплексных чисел.
 * @param N Длина массива (степень двойки).
 * @param inverse Направление БПФ (false – прямое, true – обратное).
 */
void fft_openmp(std::complex<double> *data, int N, bool inverse)
{
    // Бит-реверсивная перестановка (последовательная, но быстрая)
    extern void bit_reverse(std::complex<double> *, int);
    bit_reverse(data, N);

    int sign = inverse ? 1 : -1;

    for (int len = 2; len <= N; len <<= 1)
    {
        double angle = 2.0 * M_PI / len * sign;
        std::complex<double> wlen(std::cos(angle), std::sin(angle));

        // Распределяем итерации внешнего цикла (по блокам бабочек) между потоками
        #pragma omp parallel for schedule(static) if(len >= MIN_PARALLEL_LEN)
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
        // После яруса неявный барьер (конец параллельной области)
    }

    // Масштабирование для обратного БПФ
    if (inverse)
    {
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < N; ++i)
        {
            data[i] /= static_cast<double>(N);
        }
    }
}
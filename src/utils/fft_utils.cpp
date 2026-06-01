/**
 * @file fft_utils.cpp
 * @brief Реализация вспомогательных функций.
 */

#include "fft_utils.h"
#include <cmath>
#include <stdexcept>
#include <vector>
#include <complex>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif


void bit_reverse(std::complex<double> *data, int N)
{
    int j = 0;
    for (int i = 1; i < N - 1; ++i)
    {
        int mask = N >> 1;
        while (j & mask)
        {
            j ^= mask;
            mask >>= 1;
        }
        j ^= mask;
        if (i < j)
        {
            std::swap(data[i], data[j]);
        }
    }
}

std::vector<std::complex<double>> generate_test_signal(int N)
{
    std::vector<std::complex<double>> signal(N);
    for (int i = 0; i < N; ++i)
    {
        // Сигнал: 3*sin(2π*5*i/N) + 2*sin(2π*20*i/N)
        double val = 3.0 * std::sin(2.0 * M_PI * 5 * i / N) +
                     2.0 * std::sin(2.0 * M_PI * 20 * i / N);
        signal[i] = std::complex<double>(val, 0.0);
    }
    return signal;
}

bool compare_fft(const std::complex<double> *a,
                 const std::complex<double> *b,
                 int N,
                 double tolerance)
{
    for (int i = 0; i < N; ++i)
    {
        if (std::abs(a[i].real() - b[i].real()) > tolerance ||
            std::abs(a[i].imag() - b[i].imag()) > tolerance)
            return false;
    }
    return true;
}

int reverseBits(int value, int numberBitsToReverse) {
    int reversed = 0;
    for (int i = 0; i < numberBitsToReverse; i++) {
        reversed <<= 1;
        reversed |= value & 1;
        value >>= 1;
    }
    return reversed;
}

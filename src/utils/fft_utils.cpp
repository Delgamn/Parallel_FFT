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

/**
 * @brief Бит-реверсивная перестановка элементов массива длиной N (степень двойки).
 *
 * Переставляет элементы так, что индекс i заменяется на число,
 * полученное зеркальным отражением битов i (в пределах log2(N) бит).
 *
 * @param data Массив для перестановки (in-place).
 * @param N Длина массива.
 */
void bit_reverse(std::complex<double> *data, int N)
{
    int j = 0;
    int log2N = static_cast<int>(std::log2(N));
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
        double diff_real = std::abs(a[i].real() - b[i].real());
        double diff_imag = std::abs(a[i].imag() - b[i].imag());
        if (diff_real - tolerance > 0 || diff_imag - tolerance > 0)
        {
            return false;
        }
    }
    return true;
}
// Деление на два
bool isPowerOfTwo(size_t n)
{
    return (n & (n - 1)) == 0;
}

void print_elements(const std::complex<double> *data, const int N)
{
    for (int i = 0; i < N; ++i)
        std::cout << data[i] << ' ';
    std::cout << std::endl;
}
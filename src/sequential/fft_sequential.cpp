/**
 * @file fft_sequential.cpp
 * @brief Реализация последовательного алгоритма БПФ (Кули–Тьюки).
 */

#include "fft_sequential.h"
#include <cmath>
#include <algorithm>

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
static void bit_reverse(std::complex<double>* data, int N) {
    int j = 0;
    int log2N = static_cast<int>(std::log2(N));
    for (int i = 1; i < N - 1; ++i) {
        int mask = N >> 1;
        while (j & mask) {
            j ^= mask;
            mask >>= 1;
        }
        j ^= mask;
        if (i < j) {
            std::swap(data[i], data[j]);
        }
    }
}

void fft_sequential(std::complex<double>* data, int N, bool inverse) {
    // Шаг 1: бит-реверсивная перестановка
    bit_reverse(data, N);

    // Знак экспоненты: -1 для прямого БПФ, +1 для обратного
    int sign = inverse ? 1 : -1;

    // Шаг 2: ярусы бабочек
    for (int len = 2; len <= N; len <<= 1) {
        // Угол для поворотных коэффициентов текущего яруса
        double angle = 2.0 * M_PI / len * sign;
        // Основной поворотный множитель W_len = exp(-i * 2π/len * sign)
        std::complex<double> wlen(std::cos(angle), std::sin(angle));

        for (int i = 0; i < N; i += len) {
            std::complex<double> w(1.0, 0.0); // текущий поворотный коэффициент
            for (int j = 0; j < len / 2; ++j) {
                std::complex<double> u = data[i + j];
                std::complex<double> v = data[i + j + len / 2] * w;
                data[i + j] = u + v;
                data[i + j + len / 2] = u - v;
                w *= wlen; // переход к следующему коэффициенту
            }
        }
    }

    // Если обратное БПФ – масштабируем результат на 1/N
    if (inverse) {
        for (int i = 0; i < N; ++i) {
            data[i] /= static_cast<double>(N);
        }
    }
}
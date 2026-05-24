/**
 * @file fft_sequential.h
 * @brief Заголовочный файл для последовательного алгоритма БПФ (Кули–Тьюки).
 */

#ifndef FFT_SEQUENTIAL_H
#define FFT_SEQUENTIAL_H

#include <complex>

/**
 * @brief Выполняет одномерное быстрое преобразование Фурье (БПФ) in-place.
 *
 * Алгоритм: Кули–Тьюки с прореживанием по времени (decimation-in-time).
 * Длина преобразования N должна быть степенью двойки.
 *
 * @param data Указатель на массив комплексных чисел (длиной N).
 * @param N Длина массива (степень двойки, N >= 2).
 * @param inverse Направление преобразования:
 *                - false – прямое БПФ (знак экспоненты "-").
 *                - true  – обратное БПФ (знак экспоненты "+", результат делится на N).
 */
void fft_sequential(std::complex<double>* data, int N, bool inverse);

#endif // FFT_SEQUENTIAL_H
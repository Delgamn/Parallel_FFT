/**
 * @file fft_utils.h
 * @brief Утилиты для тестирования и замера времени.
 */

#ifndef FFT_UTILS_H
#define FFT_UTILS_H

#include <complex>
#include <chrono>
#include <vector>
#include <string>
#include <iostream>

/**
 * @brief Генерирует тестовый сигнал: сумма двух синусоид с разными частотами.
 *
 * @param N Длина сигнала (степень двойки).
 * @return std::vector<std::complex<double>> Вектор комплексных отсчётов (мнимая часть равна 0.0).
 */
std::vector<std::complex<double>> generate_test_signal(int N);

/**
 * @brief Бит-реверсивная перестановка.
 * @param data Массив длиной N.
 * @param N Степень двойки.
 */
void bit_reverse(std::complex<double>* data, int N);

/**
 * @brief Сравнивает два комплексных массива с заданной абсолютной погрешностью.
 *
 * @param a Первый массив.
 * @param b Второй массив.
 * @param N Длина массивов.
 * @param tolerance Допустимая абсолютная погрешность для каждой компоненты.
 * @return true, если все элементы совпадают в пределах tolerance.
 */
bool compare_fft(const std::complex<double>* a,
                 const std::complex<double>* b,
                 int N,
                 double tolerance = 1e-6);

/**
 * @brief Простой класс для замера времени выполнения (через std::chrono::high_resolution_clock).
 */
class Timer {
public:
    Timer() : start_(std::chrono::high_resolution_clock::now()) {}

    /**
     * @brief Сбрасывает точку отсчёта.
     */
    void reset() {
        start_ = std::chrono::high_resolution_clock::now();
    }

    /**
     * @brief Возвращает прошедшее время в миллисекундах с момента создания или последнего сброса.
     */
    double elapsed_ms() const {
        auto end = std::chrono::high_resolution_clock::now();
        return std::chrono::duration<double, std::milli>(end - start_).count();
    }

private:
    std::chrono::high_resolution_clock::time_point start_;
};

void print_elements(const std::complex<double> *data, const int N);
#endif // FFT_UTILS_H
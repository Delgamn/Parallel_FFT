/**
 * @file main_openmp.cpp
 * @brief Тестовый запуск OpenMP-версии БПФ.
 */

#include <iostream>
#include <vector>
#include <complex>
#include <omp.h>
// #include "fft_sequential.h"   // объявление fft_openmp (оно же будет в fft_openmp.h? Нет, мы объявим отдельно)
#include "fft_utils.h"

// Объявление функции (можно вынести в отдельный заголовок, но пока так)
void fft_openmp(std::complex<double>* data, int N, bool inverse);

int main() {
    const int N = 1 << 20;  // 1048576
    auto signal = generate_test_signal(N);
    std::vector<std::complex<double>> original = signal;

    // Задаём число потоков (можно и через переменную окружения)
    int max_threads = omp_get_max_threads();
    std::cout << "Максимальное число потоков: " << max_threads << std::endl;

    Timer t;
    fft_openmp(signal.data(), N, false);
    double time_fft = t.elapsed_ms();

    t.reset();
    fft_openmp(signal.data(), N, true); // обратное
    double time_ifft = t.elapsed_ms();

    if (compare_fft(original.data(), signal.data(), N, 1e-6)) {
        std::cout << "Тест пройден: прямое + обратное БПФ (OpenMP) восстановили сигнал.\n";
    } else {
        std::cout << "Ошибка!\n";
        return 1;
    }

    std::cout << "Время прямого БПФ: " << time_fft << " мс\n";
    std::cout << "Время обратного БПФ: " << time_ifft << " мс\n";

    return 0;
}
/**
 * @file main.cpp
 * @brief Тестовый запуск последовательного БПФ.
 */

#include <iostream>
#include <vector>
#include <complex>
#include "fft_sequential.h"
#include "fft_utils.h"

int main() {
    const int N = 1024;  // Размер должен быть степенью двойки
    auto signal = generate_test_signal(N);

    // Копия для проверки через прямое + обратное БПФ
    std::vector<std::complex<double>> original = signal;

    // Прямое БПФ
    Timer t;
    fft_sequential(signal.data(), N, false);
    double time_fft = t.elapsed_ms();

    // Обратное БПФ (восстановление сигнала)
    t.reset();
    fft_sequential(signal.data(), N, true);
    double time_ifft = t.elapsed_ms();

    // Сравниваем восстановленный сигнал с исходным
    if (compare_fft(original.data(), signal.data(), N, 1e-6)) {
        std::cout << "Тест пройден: прямое + обратное БПФ восстановили исходный сигнал.\n";
    } else {
        std::cout << "Ошибка: сигнал не совпадает!\n";
        return 1;
    }

    std::cout << "Время прямого БПФ: " << time_fft << " мс\n";
    std::cout << "Время обратного БПФ: " << time_ifft << " мс\n";

    return 0;
}
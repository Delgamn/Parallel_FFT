/**
 * @file main_sequential.cpp
 * @brief Тестовый запуск последовательного БПФ.
 */

#include <iostream>
#include <vector>
#include <complex>
#include "fft_sequential.h"
#include "fft_utils.h"

int main(int argc, char** argv) {
    
    int N = (argc > 1) ? std::atoi(argv[1]) : (1 << 20);

    auto signal = generate_test_signal(N);
    std::vector<std::complex<double>> original = signal;

    Timer t;
    fft_sequential(signal.data(), N, false);
    double elapsed = t.elapsed_ms();

    // Единый формат вывода
    std::cout << "TIME: " << elapsed << " ms" << std::endl;

    // Опционально проверка (только при малых N, чтобы не тратить время)
    if (N <= (1 << 20)) {
        fft_sequential(signal.data(), N, true);
        if (compare_fft(original.data(), signal.data(), N, 1e-6)) {
            std::cerr << "TEST PASSED" << std::endl;
        } else {
            std::cerr << "TEST FAILED" << std::endl;
        }
    }

    return 0;
}
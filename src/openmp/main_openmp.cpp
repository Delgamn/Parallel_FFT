#include <iostream>
#include <cstdlib>
#include <vector>
#include <complex>
#include <cstring>
#include "omp.h"
#include "fft_utils.h"

void fft_openmp(std::complex<double>* data, int N, bool inverse);

int main(int argc, char **argv) {
    int N = (argc > 1) ? std::atoi(argv[1]) : (1 << 20);
    bool check = (argc > 2 && std::string(argv[2]) == "check");

    auto signal = generate_test_signal(N);
    std::vector<std::complex<double>> original = signal;

    Timer t;
    fft_openmp(signal.data(), N, false);
    double elapsed = t.elapsed_ms();
    std::cout << "TIME: " << elapsed << " ms" << std::endl;

    if (check) {
        fft_openmp(signal.data(), N, true);
        if (compare_fft(original.data(), signal.data(), N, 1e-6))
            std::cerr << "TEST PASSED" << std::endl;
        else
            std::cerr << "TEST FAILED" << std::endl;
    }
    return 0;
}
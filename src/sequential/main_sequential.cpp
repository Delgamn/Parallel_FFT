#include <iostream>
#include <vector>
#include <complex>
#include <cstring>
#include "fft_sequential.h"
#include "fft_utils.h"

int main(int argc, char **argv) {
    int N = (argc > 1) ? std::atoi(argv[1]) : (1 << 20);
    bool check = (argc > 2 && std::string(argv[2]) == "check");

    auto signal = generate_test_signal(N);
    std::vector<std::complex<double>> original = signal;

    Timer t;
    fft_sequential(signal.data(), N, false);
    double elapsed = t.elapsed_ms();
    std::cout << "TIME: " << elapsed << " ms" << std::endl;

    if (check) {
        fft_sequential(signal.data(), N, true);
        if (compare_fft(original.data(), signal.data(), N, 1e-6))
            std::cerr << "TEST PASSED" << std::endl;
        else
            std::cerr << "TEST FAILED" << std::endl;
    }
    return 0;
}
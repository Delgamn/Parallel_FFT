/**
 * @file bench_fftw.cpp
 * @brief Замер времени БПФ с помощью FFTW3 (прямое преобразование).
 */
#include <iostream>
#include <cstdlib>
#include <complex>
#include <fftw3.h>
#include <chrono>

int main(int argc, char** argv) {
    int N = (argc > 1) ? std::atoi(argv[1]) : (1 << 20);

    fftw_complex *in  = (fftw_complex*) fftw_malloc(sizeof(fftw_complex) * N);
    fftw_complex *out = (fftw_complex*) fftw_malloc(sizeof(fftw_complex) * N);

    for (int i = 0; i < N; ++i) {
        double val = 3.0 * sin(2.0 * M_PI * 5 * i / N) +
                     2.0 * sin(2.0 * M_PI * 20 * i / N);
        in[i][0] = val;
        in[i][1] = 0.0;
    }

    fftw_plan p = fftw_plan_dft_1d(N, in, out, FFTW_FORWARD, FFTW_MEASURE);

    auto start = std::chrono::high_resolution_clock::now();
    fftw_execute(p);
    auto end   = std::chrono::high_resolution_clock::now();
    double ms  = std::chrono::duration<double, std::milli>(end - start).count();

    std::cout << "TIME: " << ms << " ms" << std::endl;

    fftw_destroy_plan(p);
    fftw_free(in);
    fftw_free(out);
    return 0;
}
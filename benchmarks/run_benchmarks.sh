#!/bin/bash
# run_benchmarks.sh – автоматический прогон всех версий БПФ

BUILD_DIR="./build"
SEQ_BIN="$BUILD_DIR/src/sequential/sequential_fft"
OMP_BIN="$BUILD_DIR/src/openmp/openmp_fft"
MPI_BIN="$BUILD_DIR/src/mpi/mpi_fft"
HYBRID_BIN="$BUILD_DIR/src/hybrid/hybrid_fft"
OUTPUT="./benchmarks/results.csv"

if [ ! -f "$SEQ_BIN" ]; then
    echo "Соберите проект: cd build && cmake .. && cmake --build ."
    exit 1
fi

echo "version,N,np,omp_threads,time_ms" > "$OUTPUT"

# Размеры (можно менять)
N_LIST=(65536 262144 1048576 4194304)
OMP_THREADS=(1 2 4)
NP_LIST=(1 2 4)

# Последовательная версия
echo "--- Sequential ---"
for N in "${N_LIST[@]}"; do
    out=$("$SEQ_BIN" "$N")
    time_ms=$(echo "$out" | grep "TIME:" | awk '{print $2}')
    echo "sequential,$N,1,1,$time_ms" >> "$OUTPUT"
done

# OpenMP
echo "--- OpenMP ---"
for N in "${N_LIST[@]}"; do
    for th in "${OMP_THREADS[@]}"; do
        out=$(OMP_NUM_THREADS=$th "$OMP_BIN" "$N")
        time_ms=$(echo "$out" | grep "TIME:" | awk '{print $2}')
        echo "openmp,$N,1,$th,$time_ms" >> "$OUTPUT"
    done
done

# MPI (1 поток OpenMP внутри)
echo "--- MPI ---"
for N in "${N_LIST[@]}"; do
    for np in "${NP_LIST[@]}"; do
        if [ $((N % np)) -ne 0 ]; then continue; fi
        out=$(mpiexec -np $np "$MPI_BIN" "$N" 2>/dev/null)
        time_ms=$(echo "$out" | grep "TIME:" | awk '{print $2}')
        echo "mpi,$N,$np,1,$time_ms" >> "$OUTPUT"
    done
done

# Гибридная версия
echo "--- Hybrid ---"
for N in "${N_LIST[@]}"; do
    for np in "${NP_LIST[@]}"; do
        if [ $((N % np)) -ne 0 ]; then continue; fi
        for th in "${OMP_THREADS[@]}"; do
            out=$(OMP_NUM_THREADS=$th mpiexec -np $np "$HYBRID_BIN" "$N" 2>/dev/null)
            time_ms=$(echo "$out" | grep "TIME:" | awk '{print $2}')
            echo "hybrid,$N,$np,$th,$time_ms" >> "$OUTPUT"
        done
    done
done

echo "Готово. Результаты в $OUTPUT"
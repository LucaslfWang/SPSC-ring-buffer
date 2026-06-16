
#pragma once
#include <omp.h>

// Fibonacci
long long fib(int n)
{
    if (n <= 1)
        return n;
    return fib(n - 1) + fib(n - 2);
}

// timer
struct Timer
{
    double start;
    Timer() { start = omp_get_wtime(); }
    double elapsed() const { return omp_get_wtime() - start; }
};

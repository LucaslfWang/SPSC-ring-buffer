
#include <iostream>
#include <vector>
#include <queue>
#include <atomic>
#include <numeric>
#include <omp.h>

#include "src/utils.cpp"
#include "src/spsc.cpp"

// ------------------ For exp 1: Compute ------------------

void experiment_compute_spsc() {

    std::cout << " Compute-heavy with SPSC + OpenMP \n";

    const int NUM_TASKS = 500; // 
    const int FIB_N = 30;  // Fibonacci n
    SPSCQueue<int, 1024> q;     // SPSC
    std::atomic<bool> done{false};
    long long global_sum = 0; 

    Timer timer;

#pragma omp parallel num_threads(2)
    {
        int tid = omp_get_thread_num();
        if (tid == 0)
        {
            // produce
            for (int i = 0; i < NUM_TASKS; ++i)
            {
                int task = i;
                while (!q.enqueue(task))
                {
                    // yield
                }
            }
            done.store(true, std::memory_order_release);
        }
        else
        {
            // consume
            long long local_sum = 0;
            int task;
            while (true)
            {
                if (q.dequeue(task))
                {
                    (void)task; // fake
                    local_sum += fib(FIB_N);
                }
                else if (done.load(std::memory_order_acquire))
                {
                    while (q.dequeue(task))
                    {
                        local_sum += fib(FIB_N);
                    }
                    break;
                }
            }

#pragma omp atomic
            global_sum += local_sum;
        }
    }

    double t = timer.elapsed();
    std::cout << "Result sum: " << global_sum << "\n";
    std::cout << "Time: " << t << " s\n\n";
}

// pure OpenMP
void experiment_compute_pure_omp() {
    std::cout << " Compute-heavy with pure OpenMP \n";

    const int NUM_TASKS = 500;
    const int FIB_N = 30;
    const int NUM_THREADS = 2; // 

    long long global_sum = 0;
    Timer timer;

#pragma omp parallel for reduction(+ : global_sum) num_threads(NUM_THREADS)
    for (int i = 0; i < NUM_TASKS; ++i)
    {
        (void)i;
        global_sum += fib(FIB_N);
    }

    double t = timer.elapsed();
    std::cout << "Result sum: " << global_sum << "\n";
    std::cout << "Time: " << t << " s\n\n";
}

// ------------------ Exp 2: communicate ------------------


void experiment_comm_spsc() {
    std::cout << " Communicate-heavy with SPSC + OpenMP \n";

    const int NUM_TASKS = 1'000'0;
    SPSCQueue<int, 1024> q;
    std::atomic<bool> done{false};
    long long global_sum = 0;

    Timer timer;

#pragma omp parallel num_threads(2)
    {
        int tid = omp_get_thread_num();
        if (tid == 0)
        {
            for (int i = 0; i < NUM_TASKS; ++i)
            {
                int value = 1;
                while (!q.enqueue(value))
                {
                    // yield
                }
            }
            done.store(true, std::memory_order_release);
        }
        else
        {
            long long local_sum = 0;
            int value;
            while (true)
            {
                if (q.dequeue(value))
                {
                    local_sum += value;
                }
                else if (done.load(std::memory_order_acquire))
                {
                    while (q.dequeue(value))
                    {
                        local_sum += value;
                    }
                    break;
                }
            }
#pragma omp atomic
            global_sum += local_sum;
        }
    }

    double t = timer.elapsed();
    std::cout << "Sum of all values = " << global_sum
              << " (expected " << NUM_TASKS << ")\n";
    std::cout << "Time: " << t << " s\n\n";
}

// pure OpenMP
void experiment_comm_pure_omp() {
    std::cout << " Communicate-heavy with pure OpenMP (std::queue + critical) \n";

    const int NUM_TASKS = 1'000'0;
    std::queue<int> q;
    std::atomic<bool> done{false};
    long long global_sum = 0;

    Timer timer;

#pragma omp parallel sections num_threads(2)
    {
#pragma omp section
        {
            for (int i = 0; i < NUM_TASKS; ++i)
            {
                int value = 1;
#pragma omp critical
                {
                    q.push(value);
                }
            }
            done.store(true, std::memory_order_release);
        }

#pragma omp section
        {
            long long local_sum = 0;
            while (true)
            {
                int value = 0;
                bool ok = false;
#pragma omp critical
                {
                    if (!q.empty())
                    {
                        value = q.front();
                        q.pop();
                        ok = true;
                    }
                }
                if (ok)
                {
                    local_sum += value;
                }
                else if (done.load(std::memory_order_acquire))
                {

                    break;
                }
            }
#pragma omp atomic
            global_sum += local_sum;
        }
    }

    double t = timer.elapsed();
    std::cout << "Sum of all values = " << global_sum
              << " (expected " << NUM_TASKS << ")\n";
    std::cout << "Time: " << t << " s\n\n";
}

// ------------------ Exp 3：memory ------------------


void experiment_mem_spsc()
{
    std::cout << " Memory-heavy with SPSC + OpenMP \n";

    const std::size_t N = 50'000'0; 

    const std::size_t batch = 10'000;

    std::vector<double> data(N);
    // inti
#pragma omp parallel for
    for (std::size_t i = 0; i < N; ++i)
    {
        data[i] = 1.0; 
    }

    SPSCQueue<std::size_t, 1024> q; 
    std::atomic<bool> done{false};
    double global_sum = 0.0;

    Timer timer;

#pragma omp parallel num_threads(2)
    {
        int tid = omp_get_thread_num();
        if (tid == 0)
        {
            // Produce
            for (std::size_t start = 0; start < N; start += batch)
            {
                while (!q.enqueue(start))
                {
                    // yield.
                }
            }
            done.store(true, std::memory_order_release);
        }
        else
        {
            // Consume
            double local_sum = 0.0;
            std::size_t start;
            while (true)
            {
                if (q.dequeue(start))
                {
                    std::size_t end = std::min(start + batch, N);
                    for (std::size_t i = start; i < end; ++i)
                    {
                        local_sum += data[i];
                    }
                }
                else if (done.load(std::memory_order_acquire))
                {
                    // 
                    while (q.dequeue(start))
                    {
                        std::size_t end = std::min(start + batch, N);
                        for (std::size_t i = start; i < end; ++i)
                        {
                            local_sum += data[i];
                        }
                    }
                    break;
                }
            }
#pragma omp atomic
            global_sum += local_sum;
        }
    }

    double t = timer.elapsed();
    std::cout << "Sum = " << global_sum
              << " (expected " << static_cast<double>(N) << ")\n";
    std::cout << "Time: " << t << " s\n\n";
}


void experiment_mem_pure_omp()
{
    std::cout << " Memory-heavy with pure OpenMP \n";

    const std::size_t N = 50'000'0;

    std::vector<double> data(N);
#pragma omp parallel for
    for (std::size_t i = 0; i < N; ++i)
    {
        data[i] = 1.0;
    }

    double global_sum = 0.0;
    Timer timer;

#pragma omp parallel for reduction(+ : global_sum)
    for (std::size_t i = 0; i < N; ++i)
    {
        global_sum += data[i];
    }

    double t = timer.elapsed();
    std::cout << "Sum = " << global_sum
              << " (expected " << static_cast<double>(N) << ")\n";
    std::cout << "Time: " << t << " s\n\n";
}


int main()
{
    std::cout << " Concurrent Queue + OpenMP Project Test: \n\n";

    // 1. compute
    experiment_compute_spsc();
    experiment_compute_pure_omp();

    // 2. data comm
    experiment_comm_spsc();
    experiment_comm_pure_omp();

    // 3. memory
    experiment_mem_spsc();
    experiment_mem_pure_omp();

    return 0;
}

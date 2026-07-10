/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3816
 * Dataset record id: teacher::codenet_9250ebc80854d93c_variant_b::grounded_direct_v1
 * sample_id: codenet_9250ebc80854d93c_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: vec1d_int
 *
 * The scalar implementation is kept in a disabled block so this file
 * can still be opened or compiled with only the active RVV function visible.
 */

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <math.h>
#include <riscv_vector.h>

/* ===== Scalar function from the prompt ===== */
#if 0
int count_digit_sum_paths_2d(int d, int n, unsigned long long *table, int cols) {
    if (d < 0 || n < 0 || cols <= 0 || cols <= n || table == 0) {
        return 0;
    }

    for (int row = 0; row <= d; ++row) {
        unsigned long long *row_ptr = table + row * cols;
        for (int col = 0; col < cols; ++col) {
            row_ptr[col] = 0ULL;
        }
    }

    table[0] = 1ULL;

    for (int row = 1; row <= d; ++row) {
        unsigned long long *prev = table + (row - 1) * cols;
        unsigned long long *curr = table + row * cols;
        for (int sum = 0; sum <= n; ++sum) {
            unsigned long long acc = 0ULL;
            int start = sum - 9;
            if (start < 0) {
                start = 0;
            }
            for (int k = start; k <= sum; ++k) {
                acc += prev[k];
            }
            curr[sum] = acc;
        }
    }

    return (int)(table[d * cols + n]);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_digit_sum_paths_2d(int d, int n, unsigned long long *table, int cols)
{
    if (d < 0 || n < 0 || cols <= 0 || cols <= n || table == 0) {
        return 0;
    }

    for (int row = 0; row <= d; ++row) {
        unsigned long long *row_ptr = table + (size_t)row * (size_t)cols;
        for (int col = 0; col < cols;) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(cols - col));
            vuint64m1_t vz = __riscv_vmv_v_x_u64m1(0ULL, vl);
            __riscv_vse64_v_u64m1((uint64_t *)(row_ptr + col), vz, vl);
            col += (int)vl;
        }
    }

    table[0] = 1ULL;

    for (int row = 1; row <= d; ++row) {
        unsigned long long *prev = table + (size_t)(row - 1) * (size_t)cols;
        unsigned long long *curr = table + (size_t)row * (size_t)cols;

        int sum = 0;
        int scalar_end = n < 8 ? n : 8;
        for (; sum <= scalar_end; ++sum) {
            unsigned long long acc = 0ULL;
            for (int k = 0; k <= sum; ++k) {
                acc += prev[k];
            }
            curr[sum] = acc;
        }

        for (; sum <= n;) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(n - sum + 1));
            vuint64m1_t vacc = __riscv_vmv_v_x_u64m1(0ULL, vl);

            for (int off = 0; off < 10; ++off) {
                vuint64m1_t v = __riscv_vle64_v_u64m1((const uint64_t *)(prev + (sum - off)), vl);
                vacc = __riscv_vadd_vv_u64m1(vacc, v, vl);
            }

            __riscv_vse64_v_u64m1((uint64_t *)(curr + sum), vacc, vl);
            sum += (int)vl;
        }
    }

    return (int)(table[(size_t)d * (size_t)cols + (size_t)n]);
}

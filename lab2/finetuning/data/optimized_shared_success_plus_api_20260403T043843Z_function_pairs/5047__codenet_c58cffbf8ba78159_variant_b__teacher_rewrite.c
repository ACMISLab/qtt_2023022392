/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5047
 * Dataset record id: teacher::codenet_c58cffbf8ba78159_variant_b::grounded_direct_v1
 * sample_id: codenet_c58cffbf8ba78159_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: mat2d_int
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
void reduce_matrix_by_row_gcd(unsigned long long *matrix, int rows, int cols) {
    if (!matrix || rows <= 0 || cols <= 0) {
        return;
    }

    int r = 0;
    while (r < rows) {
        unsigned long long g = 0ULL;
        int c = 0;

        while (c < cols) {
            unsigned long long x = matrix[(long long)r * cols + c];
            if (x != 0ULL) {
                if (g == 0ULL) {
                    g = x;
                } else {
                    unsigned long long a = g;
                    unsigned long long b = x;
                    while (b != 0ULL) {
                        unsigned long long rem = a % b;
                        a = b;
                        b = rem;
                    }
                    g = a;
                }
            }
            c++;
        }

        if (g > 1ULL) {
            c = 0;
            while (c < cols) {
                long long idx = (long long)r * cols + c;
                matrix[idx] /= g;
                c++;
            }
        }

        r++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void reduce_matrix_by_row_gcd(unsigned long long *matrix, int rows, int cols) {
    if (!matrix || rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        unsigned long long g = 0ULL;
        long long row_base = (long long)r * (long long)cols;
        unsigned long long *row = matrix + row_base;

        for (int c = 0; c < cols; ++c) {
            unsigned long long x = row[c];
            if (x != 0ULL) {
                if (g == 0ULL) {
                    g = x;
                } else {
                    unsigned long long a = g;
                    unsigned long long b = x;
                    while (b != 0ULL) {
                        unsigned long long rem = a % b;
                        a = b;
                        b = rem;
                    }
                    g = a;
                }
            }
        }

        if (g > 1ULL) {
            int c = 0;
            while (c < cols) {
                size_t vl = __riscv_vsetvl_e64m8((size_t)(cols - c));
                vuint64m8_t v = __riscv_vle64_v_u64m8((const uint64_t *)(const void *)(row + c), vl);
                vuint64m8_t q = __riscv_vdivu_vx_u64m8(v, (uint64_t)g, vl);
                __riscv_vse64_v_u64m8((uint64_t *)(void *)(row + c), q, vl);
                c += (int)vl;
            }
        }
    }
}

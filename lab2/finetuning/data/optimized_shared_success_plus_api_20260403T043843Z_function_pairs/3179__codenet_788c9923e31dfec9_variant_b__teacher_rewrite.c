/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3179
 * Dataset record id: teacher::codenet_788c9923e31dfec9_variant_b::grounded_direct_v1
 * sample_id: codenet_788c9923e31dfec9_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
int prime_stride_neighborhood_blend(
    int rows,
    int cols,
    int limit,
    const int input[rows][cols],
    int output[rows][cols],
    unsigned char *isprime
) {
    if (rows <= 0 || cols <= 0 || limit < 0 || input == 0 || output == 0 || isprime == 0) {
        return 0;
    }

    int total = rows * cols;
    int upper = limit < (total - 1) ? limit : (total - 1);

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            output[r][c] = input[r][c];
        }
    }

    for (int i = 0; i <= upper; ++i) {
        isprime[i] = 1;
    }
    if (upper >= 0) {
        isprime[0] = 0;
    }
    if (upper >= 1) {
        isprime[1] = 0;
    }

    for (int i = 2; i * i <= upper; ++i) {
        if (isprime[i]) {
            for (int j = i * i; j <= upper; j += i) {
                isprime[j] = 0;
            }
        }
    }

    int touched = 0;
    for (int p = 2; p <= upper; ++p) {
        if (!isprime[p]) {
            continue;
        }
        for (int linear = 2 * p; linear < total; linear += p) {
            int r = linear / cols;
            int c = linear % cols;
            int local_sum = 0;

            int r_begin = r > 0 ? r - 1 : r;
            int r_end = (r + 1 < rows) ? r + 1 : r;
            int c_begin = c > 0 ? c - 1 : c;
            int c_end = (c + 1 < cols) ? c + 1 : c;

            for (int rr = r_begin; rr <= r_end; ++rr) {
                for (int cc = c_begin; cc <= c_end; ++cc) {
                    local_sum += input[rr][cc];
                }
            }

            output[r][c] += local_sum;
            ++touched;
        }
    }

    return touched;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int prime_stride_neighborhood_blend(int rows, int cols, int limit, const int input[rows][cols], int output[rows][cols], unsigned char *isprime)
{
    if (rows <= 0 || cols <= 0 || limit < 0 || input == 0 || output == 0 || isprime == 0) {
        return 0;
    }

    int total = rows * cols;
    int upper = limit < (total - 1) ? limit : (total - 1);

    {
        const int *in_ptr = &input[0][0];
        int *out_ptr = &output[0][0];
        int idx = 0;
        while (idx < total) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(total - idx));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(in_ptr + idx), vl);
            __riscv_vse32_v_i32m1((int32_t *)(out_ptr + idx), v, vl);
            idx += (int)vl;
        }
    }

    {
        int i = 0;
        int n = upper + 1;
        while (i < n) {
            size_t vl = __riscv_vsetvl_e8m1((size_t)(n - i));
            vuint8m1_t vone = __riscv_vmv_v_x_u8m1(1, vl);
            __riscv_vse8_v_u8m1((uint8_t *)(isprime + i), vone, vl);
            i += (int)vl;
        }
    }
    if (upper >= 0) {
        isprime[0] = 0;
    }
    if (upper >= 1) {
        isprime[1] = 0;
    }

    for (int i = 2; i * i <= upper; ++i) {
        if (isprime[i]) {
            for (int j = i * i; j <= upper; j += i) {
                isprime[j] = 0;
            }
        }
    }

    int touched = 0;
    for (int p = 2; p <= upper; ++p) {
        if (!isprime[p]) {
            continue;
        }
        for (int linear = 2 * p; linear < total; linear += p) {
            int r = linear / cols;
            int c = linear % cols;
            int local_sum = 0;

            int r_begin = r > 0 ? r - 1 : r;
            int r_end = (r + 1 < rows) ? r + 1 : r;
            int c_begin = c > 0 ? c - 1 : c;
            int c_end = (c + 1 < cols) ? c + 1 : c;

            for (int rr = r_begin; rr <= r_end; ++rr) {
                for (int cc = c_begin; cc <= c_end; ++cc) {
                    local_sum += input[rr][cc];
                }
            }

            output[r][c] += local_sum;
            ++touched;
        }
    }

    return touched;
}

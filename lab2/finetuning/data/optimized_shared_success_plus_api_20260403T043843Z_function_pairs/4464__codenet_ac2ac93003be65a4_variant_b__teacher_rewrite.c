/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4464
 * Dataset record id: teacher::codenet_ac2ac93003be65a4_variant_b::grounded_direct_v1
 * sample_id: codenet_ac2ac93003be65a4_variant_b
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
void build_block_sum_pyramid(const int *input, int rows, int cols, int max_levels, long long *pyramid) {
    if (!input || !pyramid || rows <= 0 || cols <= 0 || max_levels <= 0) {
        return;
    }

    int plane = rows * cols;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            pyramid[r * cols + c] = (long long)input[r * cols + c];
        }
    }

    int levels = 1;
    while (levels < max_levels && levels < 30) {
        int block_size = 1 << levels;
        if (block_size > rows && block_size > cols) {
            break;
        }
        ++levels;
    }

    for (int level = 1; level < levels; ++level) {
        int prev_base = (level - 1) * plane;
        int curr_base = level * plane;
        int step = 1 << (level - 1);

        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                int r2 = r + step;
                int c2 = c + step;
                long long acc = pyramid[prev_base + r * cols + c];

                if (r2 < rows) {
                    acc += pyramid[prev_base + r2 * cols + c];
                }
                if (c2 < cols) {
                    acc += pyramid[prev_base + r * cols + c2];
                }
                if (r2 < rows && c2 < cols) {
                    acc += pyramid[prev_base + r2 * cols + c2];
                }

                pyramid[curr_base + r * cols + c] = acc;
            }
        }
    }

    for (int level = levels; level < max_levels; ++level) {
        int base = level * plane;
        for (int i = 0; i < plane; ++i) {
            pyramid[base + i] = 0;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void build_block_sum_pyramid(const int *input, int rows, int cols, int max_levels, long long *pyramid)
{
    if (!input || !pyramid || rows <= 0 || cols <= 0 || max_levels <= 0) {
        return;
    }

    int plane = rows * cols;
    int i0 = 0;
    while (i0 < plane) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(plane - i0));
        vint32m1_t vin = __riscv_vle32_v_i32m1(input + i0, vl);
        vint64m2_t vout = __riscv_vsext_vf2_i64m2(vin, vl);
        __riscv_vse64_v_i64m2((int64_t *)(pyramid + i0), vout, vl);
        i0 += (int)vl;
    }

    int levels = 1;
    while (levels < max_levels && levels < 30) {
        int block_size = 1 << levels;
        if (block_size > rows && block_size > cols) {
            break;
        }
        ++levels;
    }

    for (int level = 1; level < levels; ++level) {
        int prev_base = (level - 1) * plane;
        int curr_base = level * plane;
        int step = 1 << (level - 1);

        for (int r = 0; r < rows; ++r) {
            const int64_t *prev_row = (const int64_t *)(pyramid + prev_base + r * cols);
            int64_t *curr_row = (int64_t *)(pyramid + curr_base + r * cols);
            const int r2 = r + step;
            const int has_r2 = (r2 < rows);
            const int64_t *prev_row2 = has_r2 ? (const int64_t *)(pyramid + prev_base + r2 * cols) : (const int64_t *)0;

            int c = 0;
            int vector_limit = cols - step;
            if (vector_limit < 0) {
                vector_limit = 0;
            }

            while (c < vector_limit) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(vector_limit - c));
                vint64m1_t a = __riscv_vle64_v_i64m1(prev_row + c, vl);
                vint64m1_t right = __riscv_vle64_v_i64m1(prev_row + c + step, vl);
                vint64m1_t sum = __riscv_vadd_vv_i64m1(a, right, vl);

                if (has_r2) {
                    vint64m1_t b = __riscv_vle64_v_i64m1(prev_row2 + c, vl);
                    vint64m1_t d = __riscv_vle64_v_i64m1(prev_row2 + c + step, vl);
                    sum = __riscv_vadd_vv_i64m1(sum, b, vl);
                    sum = __riscv_vadd_vv_i64m1(sum, d, vl);
                }

                __riscv_vse64_v_i64m1(curr_row + c, sum, vl);
                c += (int)vl;
            }

            while (c < cols) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(cols - c));
                vint64m1_t a = __riscv_vle64_v_i64m1(prev_row + c, vl);
                vint64m1_t sum = a;

                if (has_r2) {
                    vint64m1_t b = __riscv_vle64_v_i64m1(prev_row2 + c, vl);
                    sum = __riscv_vadd_vv_i64m1(sum, b, vl);
                }

                __riscv_vse64_v_i64m1(curr_row + c, sum, vl);
                c += (int)vl;
            }
        }
    }

    for (int level = levels; level < max_levels; ++level) {
        int base = level * plane;
        int64_t *dst = (int64_t *)(pyramid + base);
        int i = 0;
        while (i < plane) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(plane - i));
            vint64m1_t z = __riscv_vmv_v_x_i64m1(0, vl);
            __riscv_vse64_v_i64m1(dst + i, z, vl);
            i += (int)vl;
        }
    }
}

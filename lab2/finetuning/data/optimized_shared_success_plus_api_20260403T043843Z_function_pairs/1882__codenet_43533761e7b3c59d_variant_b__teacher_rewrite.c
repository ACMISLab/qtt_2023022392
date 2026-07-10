/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1882
 * Dataset record id: teacher::codenet_43533761e7b3c59d_variant_b::grounded_direct_v1
 * sample_id: codenet_43533761e7b3c59d_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
long long matrix_neighborhood_sum_max(const int *input, int rows, int cols, int *output, int *max_neighbor_sum)
{
    if (max_neighbor_sum) {
        *max_neighbor_sum = 0;
    }
    if (!input || !output || !max_neighbor_sum || rows < 3 || cols < 3) {
        return 0;
    }

    for (int c = 0; c < cols; ++c) {
        output[c] = 0;
        output[(rows - 1) * cols + c] = 0;
    }
    for (int r = 1; r < rows - 1; ++r) {
        output[r * cols] = 0;
        output[r * cols + (cols - 1)] = 0;
    }

    int best = 0;
    int has_best = 0;
    long long total = 0;

    for (int r = 1; r < rows - 1; ++r) {
        for (int c = 1; c < cols - 1; ++c) {
            int sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int base = (r + dr) * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    sum += input[base + (c + dc)];
                }
            }

            output[r * cols + c] = sum;
            total += (long long)sum;

            if (!has_best || sum > best) {
                best = sum;
                has_best = 1;
            }
        }
    }

    *max_neighbor_sum = best;
    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long matrix_neighborhood_sum_max(const int *input, int rows, int cols, int *output, int *max_neighbor_sum)
{
    if (max_neighbor_sum) {
        *max_neighbor_sum = 0;
    }
    if (!input || !output || !max_neighbor_sum || rows < 3 || cols < 3) {
        return 0;
    }

    for (int c = 0; c < cols; ++c) {
        output[c] = 0;
        output[(rows - 1) * cols + c] = 0;
    }
    for (int r = 1; r < rows - 1; ++r) {
        output[r * cols] = 0;
        output[r * cols + (cols - 1)] = 0;
    }

    const int32_t *in32 = (const int32_t *)input;
    int32_t *out32 = (int32_t *)output;

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)(cols - 2));
    vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vlmax);
    vint32m1_t vmax = __riscv_vmv_v_x_i32m1(-2147483647 - 1, vlmax);

    for (int r = 1; r < rows - 1; ++r) {
        const int32_t *top = in32 + (r - 1) * cols;
        const int32_t *mid = in32 + r * cols;
        const int32_t *bot = in32 + (r + 1) * cols;
        int32_t *out_row = out32 + r * cols;

        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

            vint32m1_t t0 = __riscv_vle32_v_i32m1(top + c - 1, vl);
            vint32m1_t t1 = __riscv_vle32_v_i32m1(top + c, vl);
            vint32m1_t t2 = __riscv_vle32_v_i32m1(top + c + 1, vl);

            vint32m1_t m0 = __riscv_vle32_v_i32m1(mid + c - 1, vl);
            vint32m1_t m1 = __riscv_vle32_v_i32m1(mid + c, vl);
            vint32m1_t m2 = __riscv_vle32_v_i32m1(mid + c + 1, vl);

            vint32m1_t b0 = __riscv_vle32_v_i32m1(bot + c - 1, vl);
            vint32m1_t b1 = __riscv_vle32_v_i32m1(bot + c, vl);
            vint32m1_t b2 = __riscv_vle32_v_i32m1(bot + c + 1, vl);

            vint32m1_t s = __riscv_vadd_vv_i32m1(t0, t1, vl);
            s = __riscv_vadd_vv_i32m1(s, t2, vl);
            s = __riscv_vadd_vv_i32m1(s, m0, vl);
            s = __riscv_vadd_vv_i32m1(s, m1, vl);
            s = __riscv_vadd_vv_i32m1(s, m2, vl);
            s = __riscv_vadd_vv_i32m1(s, b0, vl);
            s = __riscv_vadd_vv_i32m1(s, b1, vl);
            s = __riscv_vadd_vv_i32m1(s, b2, vl);

            __riscv_vse32_v_i32m1(out_row + c, s, vl);

            vint64m2_t s64 = __riscv_vwadd_vx_i64m2(s, 0, vl);
            vsum = __riscv_vadd_vv_i64m2(vsum, s64, vl);
            vmax = __riscv_vmax_vv_i32m1(vmax, s, vl);

            c += (int)vl;
        }
    }

    vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vtotal = __riscv_vredsum_vs_i64m2_i64m1(vsum, vzero64, vlmax);
    int64_t total = 0;
    __riscv_vse64_v_i64m1(&total, vtotal, 1);

    vint32m1_t vinit32 = __riscv_vmv_v_x_i32m1(-2147483647 - 1, 1);
    vint32m1_t vbest = __riscv_vredmax_vs_i32m1_i32m1(vmax, vinit32, vlmax);
    int32_t best = 0;
    __riscv_vse32_v_i32m1(&best, vbest, 1);

    *max_neighbor_sum = (int)best;
    return (long long)total;
}

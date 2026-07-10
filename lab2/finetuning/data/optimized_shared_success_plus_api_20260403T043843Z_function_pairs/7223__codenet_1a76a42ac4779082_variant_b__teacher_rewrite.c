/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7223
 * Dataset record id: teacher::codenet_1a76a42ac4779082_variant_b::typed_lane_retry_v1
 * sample_id: codenet_1a76a42ac4779082_variant_b
 * split: val
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int max_3x3_window_sum(const int *matrix, int rows, int cols)
{
    if (matrix == 0 || rows < 3 || cols < 3)
        return 0;

    int best = 0;
    int initialized = 0;

    for (int r = 1; r < rows - 1; ++r) {
        for (int c = 1; c < cols - 1; ++c) {
            int sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                const int *row_ptr = matrix + (r + dr) * cols + (c - 1);
                for (int dc = 0; dc < 3; ++dc) {
                    sum += row_ptr[dc];
                }
            }

            if (!initialized || sum > best) {
                best = sum;
                initialized = 1;
            }
        }
    }

    return best;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int max_3x3_window_sum(const int *matrix, int rows, int cols)
{
    if (matrix == 0 || rows < 3 || cols < 3)
        return 0;

    const int window_cols = cols - 2;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)window_cols);
    vint32m1_t vbest = __riscv_vmv_v_x_i32m1(0, vlmax);
    int initialized = 0;

    for (int r = 1; r < rows - 1; ++r) {
        const int *row0 = matrix + (r - 1) * cols;
        const int *row1 = matrix + r * cols;
        const int *row2 = matrix + (r + 1) * cols;

        size_t w = 0;
        while (w < (size_t)window_cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)window_cols - w);

            const int32_t *p0 = (const int32_t *)(row0 + w);
            const int32_t *p1 = (const int32_t *)(row1 + w);
            const int32_t *p2 = (const int32_t *)(row2 + w);

            vint32m1_t r0a = __riscv_vle32_v_i32m1(p0, vl);
            vint32m1_t r0b = __riscv_vle32_v_i32m1(p0 + 1, vl);
            vint32m1_t r0c = __riscv_vle32_v_i32m1(p0 + 2, vl);
            vint32m1_t s0 = __riscv_vadd_vv_i32m1(r0a, r0b, vl);
            s0 = __riscv_vadd_vv_i32m1(s0, r0c, vl);

            vint32m1_t r1a = __riscv_vle32_v_i32m1(p1, vl);
            vint32m1_t r1b = __riscv_vle32_v_i32m1(p1 + 1, vl);
            vint32m1_t r1c = __riscv_vle32_v_i32m1(p1 + 2, vl);
            vint32m1_t s1 = __riscv_vadd_vv_i32m1(r1a, r1b, vl);
            s1 = __riscv_vadd_vv_i32m1(s1, r1c, vl);

            vint32m1_t r2a = __riscv_vle32_v_i32m1(p2, vl);
            vint32m1_t r2b = __riscv_vle32_v_i32m1(p2 + 1, vl);
            vint32m1_t r2c = __riscv_vle32_v_i32m1(p2 + 2, vl);
            vint32m1_t s2 = __riscv_vadd_vv_i32m1(r2a, r2b, vl);
            s2 = __riscv_vadd_vv_i32m1(s2, r2c, vl);

            vint32m1_t sumv = __riscv_vadd_vv_i32m1(s0, s1, vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, s2, vl);

            if (!initialized) {
                vbest = sumv;
                initialized = 1;
            } else {
                vbest = __riscv_vmax_vv_i32m1(vbest, sumv, vl);
            }

            w += vl;
        }
    }

    vint32m1_t vmin = __riscv_vmv_v_x_i32m1(INT32_MIN, vlmax);
    vint32m1_t vred = __riscv_vredmax_vs_i32m1_i32m1(vbest, vmin, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}

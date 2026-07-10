/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4040
 * Dataset record id: teacher::codenet_9ba09d2de060a44f_variant_b::grounded_direct_v1
 * sample_id: codenet_9ba09d2de060a44f_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: mat2d_fp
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
int rowwise_neighborhood_peaks(const float *src, int rows, int cols, float *response, int *peak_col) {
    if (!src || !response || !peak_col || rows <= 0 || cols <= 0) {
        return 0;
    }

    int r = 0;
    while (r < rows) {
        peak_col[r] = -1;
        ++r;
    }

    int total = rows * cols;
    int i = 0;
    while (i < total) {
        response[i] = 0.0f;
        ++i;
    }

    if (rows < 3 || cols < 3) {
        return 0;
    }

    int valid_rows = 0;
    r = 1;
    while (r < rows - 1) {
        int stack[cols];
        int top = 0;
        int c = 1;

        while (c < cols - 1) {
            int p = r * cols + c;
            float s =
                src[p - cols - 1] + src[p - cols] + src[p - cols + 1] +
                src[p - 1]        + src[p]        + src[p + 1] +
                src[p + cols - 1] + src[p + cols] + src[p + cols + 1];

            response[p] = s;

            while (top > 0 && response[r * cols + stack[top - 1]] <= s) {
                --top;
            }
            stack[top++] = c;
            ++c;
        }

        if (top > 0) {
            peak_col[r] = stack[0];
            ++valid_rows;
        }
        ++r;
    }

    return valid_rows;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int rowwise_neighborhood_peaks(const float *src, int rows, int cols, float *response, int *peak_col)
{
    if (!src || !response || !peak_col || rows <= 0 || cols <= 0) {
        return 0;
    }

    for (int r = 0; r < rows;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(rows - r));
        vint32m1_t v = __riscv_vmv_v_x_i32m1(-1, vl);
        __riscv_vse32_v_i32m1((int32_t *)(peak_col + r), v, vl);
        r += (int)vl;
    }

    for (int i = 0, total = rows * cols; i < total;) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(total - i));
        vfloat32m4_t v = __riscv_vfmv_v_f_f32m4(0.0f, vl);
        __riscv_vse32_v_f32m4(response + i, v, vl);
        i += (int)vl;
    }

    if (rows < 3 || cols < 3) {
        return 0;
    }

    int valid_rows = 0;
    for (int r = 1; r < rows - 1; ++r) {
        const float *row_above = src + (r - 1) * cols;
        const float *row_curr = src + r * cols;
        const float *row_below = src + (r + 1) * cols;
        float *row_resp = response + r * cols;

        int inner = cols - 2;
        for (int c = 1, remaining = inner; remaining > 0;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

            vfloat32m1_t a0 = __riscv_vle32_v_f32m1(row_above + c - 1, vl);
            vfloat32m1_t a1 = __riscv_vle32_v_f32m1(row_above + c, vl);
            vfloat32m1_t a2 = __riscv_vle32_v_f32m1(row_above + c + 1, vl);

            vfloat32m1_t b0 = __riscv_vle32_v_f32m1(row_curr + c - 1, vl);
            vfloat32m1_t b1 = __riscv_vle32_v_f32m1(row_curr + c, vl);
            vfloat32m1_t b2 = __riscv_vle32_v_f32m1(row_curr + c + 1, vl);

            vfloat32m1_t c0 = __riscv_vle32_v_f32m1(row_below + c - 1, vl);
            vfloat32m1_t c1 = __riscv_vle32_v_f32m1(row_below + c, vl);
            vfloat32m1_t c2 = __riscv_vle32_v_f32m1(row_below + c + 1, vl);

            vfloat32m1_t sum = __riscv_vfadd_vv_f32m1(a0, a1, vl);
            sum = __riscv_vfadd_vv_f32m1(sum, a2, vl);
            sum = __riscv_vfadd_vv_f32m1(sum, b0, vl);
            sum = __riscv_vfadd_vv_f32m1(sum, b1, vl);
            sum = __riscv_vfadd_vv_f32m1(sum, b2, vl);
            sum = __riscv_vfadd_vv_f32m1(sum, c0, vl);
            sum = __riscv_vfadd_vv_f32m1(sum, c1, vl);
            sum = __riscv_vfadd_vv_f32m1(sum, c2, vl);

            __riscv_vse32_v_f32m1(row_resp + c, sum, vl);

            c += (int)vl;
            remaining -= (int)vl;
        }

        int best_c = 1;
        float best_s = row_resp[1];
        for (int c = 2; c < cols - 1; ++c) {
            float s = row_resp[c];
            if (best_s <= s) {
                best_s = s;
                best_c = c;
            }
        }

        peak_col[r] = best_c;
        ++valid_rows;
    }

    return valid_rows;
}

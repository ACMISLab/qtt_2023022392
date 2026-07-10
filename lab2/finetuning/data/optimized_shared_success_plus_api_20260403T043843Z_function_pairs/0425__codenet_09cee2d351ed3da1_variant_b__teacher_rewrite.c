/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0425
 * Dataset record id: teacher::codenet_09cee2d351ed3da1_variant_b::grounded_direct_v1
 * sample_id: codenet_09cee2d351ed3da1_variant_b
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
int smooth_monotonic_matrix(const float *src, int rows, int cols, float *dst) {
    if (!src || !dst || rows < 3 || cols < 3) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        const float *row = src + r * cols;
        for (int c = 1; c < cols; ++c) {
            if (row[c - 1] >= row[c]) {
                return 0;
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            dst[r * cols + c] = src[r * cols + c];
        }
    }

    for (int br = 1; br < rows - 1; br += 2) {
        int r_end = br + 2;
        if (r_end > rows - 1) {
            r_end = rows - 1;
        }

        for (int bc = 1; bc < cols - 1; bc += 4) {
            int c_end = bc + 4;
            if (c_end > cols - 1) {
                c_end = cols - 1;
            }

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    const float *p = src + r * cols + c;
                    float sum =
                        p[-cols - 1] + p[-cols] + p[-cols + 1] +
                        p[-1]        + p[0]     + p[1] +
                        p[cols - 1]  + p[cols]  + p[cols + 1];
                    dst[r * cols + c] = sum * (1.0f / 9.0f);
                }
            }
        }
    }

    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int smooth_monotonic_matrix(const float *src, int rows, int cols, float *dst)
{
    if (!src || !dst || rows < 3 || cols < 3) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        const float *row = src + r * cols;
        for (int c = 1; c < cols; ++c) {
            if (row[c - 1] >= row[c]) {
                return 0;
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        const float *srow = src + r * cols;
        float *drow = dst + r * cols;
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vfloat32m1_t v = __riscv_vle32_v_f32m1(srow + c, vl);
            __riscv_vse32_v_f32m1(drow + c, v, vl);
            c += (int)vl;
        }
    }

    const float inv9 = 1.0f / 9.0f;
    for (int r = 1; r < rows - 1; ++r) {
        const float *row_m1 = src + (r - 1) * cols;
        const float *row_0 = src + r * cols;
        const float *row_p1 = src + (r + 1) * cols;
        float *drow = dst + r * cols;

        int c = 1;
        const int c_stop = cols - 1;
        while (c < c_stop) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(c_stop - c));

            vfloat32m1_t sum = __riscv_vle32_v_f32m1(row_m1 + c - 1, vl);
            vfloat32m1_t t = __riscv_vle32_v_f32m1(row_m1 + c, vl);
            sum = __riscv_vfadd_vv_f32m1(sum, t, vl);
            t = __riscv_vle32_v_f32m1(row_m1 + c + 1, vl);
            sum = __riscv_vfadd_vv_f32m1(sum, t, vl);

            t = __riscv_vle32_v_f32m1(row_0 + c - 1, vl);
            sum = __riscv_vfadd_vv_f32m1(sum, t, vl);
            t = __riscv_vle32_v_f32m1(row_0 + c, vl);
            sum = __riscv_vfadd_vv_f32m1(sum, t, vl);
            t = __riscv_vle32_v_f32m1(row_0 + c + 1, vl);
            sum = __riscv_vfadd_vv_f32m1(sum, t, vl);

            t = __riscv_vle32_v_f32m1(row_p1 + c - 1, vl);
            sum = __riscv_vfadd_vv_f32m1(sum, t, vl);
            t = __riscv_vle32_v_f32m1(row_p1 + c, vl);
            sum = __riscv_vfadd_vv_f32m1(sum, t, vl);
            t = __riscv_vle32_v_f32m1(row_p1 + c + 1, vl);
            sum = __riscv_vfadd_vv_f32m1(sum, t, vl);

            vfloat32m1_t out = __riscv_vfmul_vf_f32m1(sum, inv9, vl);
            __riscv_vse32_v_f32m1(drow + c, out, vl);
            c += (int)vl;
        }
    }

    return 1;
}

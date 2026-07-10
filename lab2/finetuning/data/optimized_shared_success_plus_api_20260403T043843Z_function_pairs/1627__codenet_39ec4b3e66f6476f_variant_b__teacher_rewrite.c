/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1627
 * Dataset record id: teacher::codenet_39ec4b3e66f6476f_variant_b::grounded_direct_v1
 * sample_id: codenet_39ec4b3e66f6476f_variant_b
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
int blend_neighbors_and_check(const int *left, const int *right, int *out, int rows, int cols, int stride) {
    if (!left || !right || !out || rows <= 0 || cols <= 0 || stride < cols) {
        return 0;
    }

    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            int idx = i * stride + j;
            if (i > 0 && i < rows - 1 && j > 0 && j < cols - 1) {
                int sum_left = 0;
                int sum_right = 0;
                for (int di = -1; di <= 1; ++di) {
                    int base = (i + di) * stride + (j - 1);
                    sum_left += left[base] + left[base + 1] + left[base + 2];
                    sum_right += right[base] + right[base + 1] + right[base + 2];
                }
                out[idx] = (sum_left - sum_right) / 3;
            } else {
                out[idx] = left[idx] - right[idx];
            }
        }
    }

    int row_ok = 1;
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols - 1; ++j) {
            int idx = i * stride + j;
            if (out[idx] > out[idx + 1]) {
                row_ok = 0;
                break;
            }
        }
        if (!row_ok) {
            break;
        }
    }

    int col_ok = 1;
    for (int j = 0; j < cols; ++j) {
        for (int i = 0; i < rows - 1; ++i) {
            int idx = i * stride + j;
            if (out[idx] > out[idx + stride]) {
                col_ok = 0;
                break;
            }
        }
        if (!col_ok) {
            break;
        }
    }

    return row_ok && col_ok;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int blend_neighbors_and_check(const int *left, const int *right, int *out, int rows, int cols, int stride)
{
    if (!left || !right || !out || rows <= 0 || cols <= 0 || stride < cols) {
        return 0;
    }

    for (int i = 0; i < rows; ++i) {
        int base_idx = i * stride;

        if (i == 0 || i == rows - 1) {
            const int32_t *lrow = (const int32_t *)(left + base_idx);
            const int32_t *rrow = (const int32_t *)(right + base_idx);
            int32_t *outrow = (int32_t *)(out + base_idx);

            for (int j = 0; j < cols; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - j));
                vint32m1_t vlv = __riscv_vle32_v_i32m1(lrow + j, vl);
                vint32m1_t vrv = __riscv_vle32_v_i32m1(rrow + j, vl);
                vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vlv, vrv, vl);
                __riscv_vse32_v_i32m1(outrow + j, vdiff, vl);
                j += (int)vl;
            }
            continue;
        }

        if (cols == 1) {
            int idx = base_idx;
            out[idx] = left[idx] - right[idx];
            continue;
        }

        out[base_idx + 0] = left[base_idx + 0] - right[base_idx + 0];

        if (cols > 2) {
            const int32_t *lm1 = (const int32_t *)(left + (i - 1) * stride);
            const int32_t *l0  = (const int32_t *)(left + (i + 0) * stride);
            const int32_t *lp1 = (const int32_t *)(left + (i + 1) * stride);

            const int32_t *rm1 = (const int32_t *)(right + (i - 1) * stride);
            const int32_t *r0  = (const int32_t *)(right + (i + 0) * stride);
            const int32_t *rp1 = (const int32_t *)(right + (i + 1) * stride);

            int32_t *outrow = (int32_t *)(out + base_idx);

            for (int j = 1; j <= cols - 2; ) {
                int remaining = (cols - 1) - j;
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

                vint32m1_t lm1_m1 = __riscv_vle32_v_i32m1(lm1 + (j - 1), vl);
                vint32m1_t lm1_0  = __riscv_vle32_v_i32m1(lm1 + (j + 0), vl);
                vint32m1_t lm1_p1 = __riscv_vle32_v_i32m1(lm1 + (j + 1), vl);

                vint32m1_t l0_m1  = __riscv_vle32_v_i32m1(l0 + (j - 1), vl);
                vint32m1_t l0_0   = __riscv_vle32_v_i32m1(l0 + (j + 0), vl);
                vint32m1_t l0_p1  = __riscv_vle32_v_i32m1(l0 + (j + 1), vl);

                vint32m1_t lp1_m1 = __riscv_vle32_v_i32m1(lp1 + (j - 1), vl);
                vint32m1_t lp1_0  = __riscv_vle32_v_i32m1(lp1 + (j + 0), vl);
                vint32m1_t lp1_p1 = __riscv_vle32_v_i32m1(lp1 + (j + 1), vl);

                vint32m1_t sumL = __riscv_vadd_vv_i32m1(lm1_m1, lm1_0, vl);
                sumL = __riscv_vadd_vv_i32m1(sumL, lm1_p1, vl);
                sumL = __riscv_vadd_vv_i32m1(sumL, l0_m1, vl);
                sumL = __riscv_vadd_vv_i32m1(sumL, l0_0, vl);
                sumL = __riscv_vadd_vv_i32m1(sumL, l0_p1, vl);
                sumL = __riscv_vadd_vv_i32m1(sumL, lp1_m1, vl);
                sumL = __riscv_vadd_vv_i32m1(sumL, lp1_0, vl);
                sumL = __riscv_vadd_vv_i32m1(sumL, lp1_p1, vl);

                vint32m1_t rm1_m1 = __riscv_vle32_v_i32m1(rm1 + (j - 1), vl);
                vint32m1_t rm1_0  = __riscv_vle32_v_i32m1(rm1 + (j + 0), vl);
                vint32m1_t rm1_p1 = __riscv_vle32_v_i32m1(rm1 + (j + 1), vl);

                vint32m1_t r0_m1  = __riscv_vle32_v_i32m1(r0 + (j - 1), vl);
                vint32m1_t r0_0   = __riscv_vle32_v_i32m1(r0 + (j + 0), vl);
                vint32m1_t r0_p1  = __riscv_vle32_v_i32m1(r0 + (j + 1), vl);

                vint32m1_t rp1_m1 = __riscv_vle32_v_i32m1(rp1 + (j - 1), vl);
                vint32m1_t rp1_0  = __riscv_vle32_v_i32m1(rp1 + (j + 0), vl);
                vint32m1_t rp1_p1 = __riscv_vle32_v_i32m1(rp1 + (j + 1), vl);

                vint32m1_t sumR = __riscv_vadd_vv_i32m1(rm1_m1, rm1_0, vl);
                sumR = __riscv_vadd_vv_i32m1(sumR, rm1_p1, vl);
                sumR = __riscv_vadd_vv_i32m1(sumR, r0_m1, vl);
                sumR = __riscv_vadd_vv_i32m1(sumR, r0_0, vl);
                sumR = __riscv_vadd_vv_i32m1(sumR, r0_p1, vl);
                sumR = __riscv_vadd_vv_i32m1(sumR, rp1_m1, vl);
                sumR = __riscv_vadd_vv_i32m1(sumR, rp1_0, vl);
                sumR = __riscv_vadd_vv_i32m1(sumR, rp1_p1, vl);

                vint32m1_t vdiff = __riscv_vsub_vv_i32m1(sumL, sumR, vl);
                vint32m1_t vout = __riscv_vdiv_vx_i32m1(vdiff, 3, vl);
                __riscv_vse32_v_i32m1(outrow + j, vout, vl);

                j += (int)vl;
            }
        }

        out[base_idx + (cols - 1)] = left[base_idx + (cols - 1)] - right[base_idx + (cols - 1)];
    }

    int row_ok = 1;
    for (int i = 0; i < rows; ++i) {
        int base_idx = i * stride;
        for (int j = 0; j < cols - 1; ++j) {
            int idx = base_idx + j;
            if (out[idx] > out[idx + 1]) {
                row_ok = 0;
                break;
            }
        }
        if (!row_ok) {
            break;
        }
    }

    int col_ok = 1;
    for (int j = 0; j < cols; ++j) {
        for (int i = 0; i < rows - 1; ++i) {
            int idx = i * stride + j;
            if (out[idx] > out[idx + stride]) {
                col_ok = 0;
                break;
            }
        }
        if (!col_ok) {
            break;
        }
    }

    return row_ok && col_ok;
}

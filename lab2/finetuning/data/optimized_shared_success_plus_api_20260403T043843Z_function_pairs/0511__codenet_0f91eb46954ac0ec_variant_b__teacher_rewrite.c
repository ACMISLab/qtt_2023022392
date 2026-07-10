/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0511
 * Dataset record id: teacher::codenet_0f91eb46954ac0ec_variant_b::grounded_direct_v1
 * sample_id: codenet_0f91eb46954ac0ec_variant_b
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
int count_neighborhood_mirror_rows(const int *a, int rows, int cols, int stride, int tolerance, int *row_error) {
    int r, c;
    int passed = 0;

    if (a == 0 || rows <= 0 || cols <= 0 || stride < cols) {
        return 0;
    }
    if (tolerance < 0) {
        tolerance = 0;
    }

    if (row_error != 0) {
        for (r = 0; r < rows; ++r) {
            row_error[r] = 0;
        }
    }

    if (rows < 3) {
        return 0;
    }

    for (r = 1; r < rows - 1; ++r) {
        int ok = 1;
        int err = 0;

        for (c = 0; c < cols / 2; ++c) {
            int rc = cols - 1 - c;
            int left_sum = a[(r - 1) * stride + c] + a[r * stride + c] + a[(r + 1) * stride + c];
            int right_sum = a[(r - 1) * stride + rc] + a[r * stride + rc] + a[(r + 1) * stride + rc];
            int diff = left_sum - right_sum;

            if (diff < 0) {
                diff = -diff;
            }
            err += diff;
            if (diff > tolerance) {
                ok = 0;
            }
        }

        if ((cols & 1) != 0) {
            int mid = cols / 2;
            int center_grad = a[(r - 1) * stride + mid] - a[(r + 1) * stride + mid];
            if (center_grad < 0) {
                center_grad = -center_grad;
            }
            err += center_grad;
        }

        if (row_error != 0) {
            row_error[r] = err;
        }
        if (ok) {
            ++passed;
        }
    }

    return passed;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_neighborhood_mirror_rows(const int *a, int rows, int cols, int stride, int tolerance, int *row_error)
{
    int passed = 0;

    if (a == 0 || rows <= 0 || cols <= 0 || stride < cols) {
        return 0;
    }
    if (tolerance < 0) {
        tolerance = 0;
    }

    if (row_error != 0) {
        for (int r = 0; r < rows; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(rows - r));
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(row_error + r, vzero, vl);
            r += (int)vl;
        }
    }

    if (rows < 3) {
        return 0;
    }

    ptrdiff_t neg_byte_stride = -(ptrdiff_t)sizeof(int);

    for (int r = 1; r < rows - 1; ++r) {
        int ok = 1;
        long long err = 0;
        int half = cols / 2;

        const int *row_top = a + (r - 1) * stride;
        const int *row_mid = a + r * stride;
        const int *row_bot = a + (r + 1) * stride;

        for (int c = 0; c < half; ) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(half - c));
            __riscv_vsetvl_e32m1(vl);

            vint32m1_t top_l = __riscv_vle32_v_i32m1(row_top + c, vl);
            vint32m1_t mid_l = __riscv_vle32_v_i32m1(row_mid + c, vl);
            vint32m1_t bot_l = __riscv_vle32_v_i32m1(row_bot + c, vl);
            vint32m1_t left_sum = __riscv_vadd_vv_i32m1(top_l, mid_l, vl);
            left_sum = __riscv_vadd_vv_i32m1(left_sum, bot_l, vl);

            int rc0 = cols - 1 - c;
            vint32m1_t top_r = __riscv_vlse32_v_i32m1(row_top + rc0, neg_byte_stride, vl);
            vint32m1_t mid_r = __riscv_vlse32_v_i32m1(row_mid + rc0, neg_byte_stride, vl);
            vint32m1_t bot_r = __riscv_vlse32_v_i32m1(row_bot + rc0, neg_byte_stride, vl);
            vint32m1_t right_sum = __riscv_vadd_vv_i32m1(top_r, mid_r, vl);
            right_sum = __riscv_vadd_vv_i32m1(right_sum, bot_r, vl);

            vint32m1_t diff = __riscv_vsub_vv_i32m1(left_sum, right_sum, vl);
            vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(diff, 0, vl);
            vint32m1_t neg = __riscv_vmul_vx_i32m1(diff, -1, vl);
            vint32m1_t absdiff = __riscv_vmerge_vvm_i32m1(diff, neg, mneg, vl);

            vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(absdiff, tolerance, vl);
            if (__riscv_vcpop_m_b32(m_gt, vl) != 0) {
                ok = 0;
            }

            __riscv_vsetvl_e64m1(vl);
            vint64m1_t z = __riscv_vmv_v_x_i64m1(0, vl);
            vint64m1_t red = __riscv_vwredsum_vs_i32m1_i64m1(absdiff, z, vl);
            err += (long long)__riscv_vmv_x_s_i64m1_i64(red);

            c += (int)vl;
        }

        if ((cols & 1) != 0) {
            int mid = cols / 2;
            int center_grad = row_top[mid] - row_bot[mid];
            if (center_grad < 0) {
                center_grad = -center_grad;
            }
            err += (long long)center_grad;
        }

        if (row_error != 0) {
            row_error[r] = (int)err;
        }
        if (ok) {
            ++passed;
        }
    }

    return passed;
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2557
 * Dataset record id: teacher::codenet_5c472c20c0ea9f85_variant_b::grounded_direct_v1
 * sample_id: codenet_5c472c20c0ea9f85_variant_b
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
int detect_ordered_neighborhood_band(const int *mat, int rows, int cols, int stride) {
    if (mat == 0 || rows < 3 || cols < 3 || stride < cols) {
        return 0;
    }

    for (int i = 1; i < rows - 1; ++i) {
        int flag = 1;
        long long prev_sum = 0;
        int has_prev = 0;

        for (int j = 1; j < cols - 1; ++j) {
            long long local_sum = 0;

            for (int di = -1; di <= 1; ++di) {
                int base = (i + di) * stride + (j - 1);
                local_sum += mat[base];
                local_sum += mat[base + 1];
                local_sum += mat[base + 2];
            }

            if (has_prev && local_sum < prev_sum) {
                flag = 0;
                break;
            }

            prev_sum = local_sum;
            has_prev = 1;
        }

        if (!flag) {
            continue;
        }

        for (int j = 1; j < cols - 1; ++j) {
            int curr = mat[i * stride + j];
            int below = mat[(i + 1) * stride + j];
            if (below < curr) {
                flag = 0;
                break;
            }
        }

        if (flag) {
            return 1;
        }
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int detect_ordered_neighborhood_band(const int *mat, int rows, int cols, int stride)
{
    if (mat == 0 || rows < 3 || cols < 3 || stride < cols) {
        return 0;
    }

    for (int i = 1; i < rows - 1; ++i) {
        int flag = 1;
        long long prev_sum = 0;
        int has_prev = 0;

        int j = 1;
        while (j < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - j));

            const int *r0 = mat + (i - 1) * stride + (j - 1);
            const int *r1 = mat + i * stride + (j - 1);
            const int *r2 = mat + (i + 1) * stride + (j - 1);

            const vint32m1_t v00 = __riscv_vle32_v_i32m1((const int32_t *)r0, vl);
            const vint32m1_t v01 = __riscv_vle32_v_i32m1((const int32_t *)(r0 + 1), vl);
            const vint32m1_t v02 = __riscv_vle32_v_i32m1((const int32_t *)(r0 + 2), vl);
            const vint32m1_t v10 = __riscv_vle32_v_i32m1((const int32_t *)r1, vl);
            const vint32m1_t v11 = __riscv_vle32_v_i32m1((const int32_t *)(r1 + 1), vl);
            const vint32m1_t v12 = __riscv_vle32_v_i32m1((const int32_t *)(r1 + 2), vl);
            const vint32m1_t v20 = __riscv_vle32_v_i32m1((const int32_t *)r2, vl);
            const vint32m1_t v21 = __riscv_vle32_v_i32m1((const int32_t *)(r2 + 1), vl);
            const vint32m1_t v22 = __riscv_vle32_v_i32m1((const int32_t *)(r2 + 2), vl);

            vint64m2_t sum = __riscv_vsext_vf2_i64m2(v00, vl);
            sum = __riscv_vadd_vv_i64m2(sum, __riscv_vsext_vf2_i64m2(v01, vl), vl);
            sum = __riscv_vadd_vv_i64m2(sum, __riscv_vsext_vf2_i64m2(v02, vl), vl);
            sum = __riscv_vadd_vv_i64m2(sum, __riscv_vsext_vf2_i64m2(v10, vl), vl);
            sum = __riscv_vadd_vv_i64m2(sum, __riscv_vsext_vf2_i64m2(v11, vl), vl);
            sum = __riscv_vadd_vv_i64m2(sum, __riscv_vsext_vf2_i64m2(v12, vl), vl);
            sum = __riscv_vadd_vv_i64m2(sum, __riscv_vsext_vf2_i64m2(v20, vl), vl);
            sum = __riscv_vadd_vv_i64m2(sum, __riscv_vsext_vf2_i64m2(v21, vl), vl);
            sum = __riscv_vadd_vv_i64m2(sum, __riscv_vsext_vf2_i64m2(v22, vl), vl);

            const long long first_val = __riscv_vmv_x_s_i64m2_i64(sum);
            const long long prev_fill = has_prev ? prev_sum : first_val;
            const vint64m2_t vprev = __riscv_vslide1up_vx_i64m2(sum, prev_fill, vl);
            const vbool32_t m_lt = __riscv_vmslt_vv_i64m2_b32(sum, vprev, vl);
            if (__riscv_vfirst_m_b32(m_lt, vl) >= 0) {
                flag = 0;
                break;
            }

            prev_sum = __riscv_vmv_x_s_i64m2_i64(__riscv_vslidedown_vx_i64m2(sum, vl - 1, vl));
            has_prev = 1;
            j += (int)vl;
        }

        if (!flag) {
            continue;
        }

        j = 1;
        while (j < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - j));

            const int *curr_ptr = mat + i * stride + j;
            const int *below_ptr = mat + (i + 1) * stride + j;

            const vint32m1_t vcurr = __riscv_vle32_v_i32m1((const int32_t *)curr_ptr, vl);
            const vint32m1_t vbelow = __riscv_vle32_v_i32m1((const int32_t *)below_ptr, vl);
            const vbool32_t m_bad = __riscv_vmslt_vv_i32m1_b32(vbelow, vcurr, vl);
            if (__riscv_vfirst_m_b32(m_bad, vl) >= 0) {
                flag = 0;
                break;
            }

            j += (int)vl;
        }

        if (flag) {
            return 1;
        }
    }

    return 0;
}

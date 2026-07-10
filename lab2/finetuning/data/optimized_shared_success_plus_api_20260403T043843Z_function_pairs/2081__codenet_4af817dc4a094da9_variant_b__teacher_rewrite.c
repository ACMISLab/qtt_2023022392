/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2081
 * Dataset record id: teacher::codenet_4af817dc4a094da9_variant_b::grounded_direct_v1
 * sample_id: codenet_4af817dc4a094da9_variant_b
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
int matrix_cross_gcd_smooth(const int *src, int rows, int cols, int stride, int *dst) {
    int i;
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || stride < cols) {
        return -1;
    }

    i = 0;
    while (i < rows) {
        int j = 0;
        while (j < cols) {
            dst[i * stride + j] = src[i * stride + j];
            j++;
        }
        i++;
    }

    if (rows < 3 || cols < 3) {
        return 0;
    }

    i = 1;
    int updated = 0;
    while (i < rows - 1) {
        int j = 1;
        const int *row_up = src + (i - 1) * stride;
        const int *row_mid = src + i * stride;
        const int *row_down = src + (i + 1) * stride;

        while (j < cols - 1) {
            int cross_h = row_mid[j - 1] + row_mid[j] + row_mid[j + 1];
            int cross_v = row_up[j] + row_mid[j] + row_down[j];
            int ring_sum = row_up[j - 1] + row_up[j] + row_up[j + 1]
                         + row_mid[j - 1] + row_mid[j + 1]
                         + row_down[j - 1] + row_down[j] + row_down[j + 1];

            int a = cross_h;
            int b = cross_v;
            if (a < 0) a = -a;
            if (b < 0) b = -b;

            if (a < b) {
                int tmp = a;
                a = b;
                b = tmp;
            }

            while (b != 0) {
                int r = a % b;
                a = b;
                b = r;
            }

            dst[i * stride + j] = (ring_sum / 8) + a;
            updated++;
            j++;
        }
        i++;
    }

    return updated;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int matrix_cross_gcd_smooth(const int *src, int rows, int cols, int stride, int *dst)
{
    int i;
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || stride < cols) {
        return -1;
    }

    i = 0;
    while (i < rows) {
        const int *src_row = src + i * stride;
        int *dst_row = dst + i * stride;
        int j = 0;
        while (j < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - j));
            vint32m1_t v = __riscv_vle32_v_i32m1(src_row + j, vl);
            __riscv_vse32_v_i32m1(dst_row + j, v, vl);
            j += (int)vl;
        }
        i++;
    }

    if (rows < 3 || cols < 3) {
        return 0;
    }

    i = 1;
    int updated = 0;
    while (i < rows - 1) {
        int j = 1;
        const int *row_up = src + (i - 1) * stride;
        const int *row_mid = src + i * stride;
        const int *row_down = src + (i + 1) * stride;

        while (j < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - j));

            vint32m1_t up_l = __riscv_vle32_v_i32m1(row_up + (j - 1), vl);
            vint32m1_t up_m = __riscv_vle32_v_i32m1(row_up + j, vl);
            vint32m1_t up_r = __riscv_vle32_v_i32m1(row_up + (j + 1), vl);

            vint32m1_t mid_l = __riscv_vle32_v_i32m1(row_mid + (j - 1), vl);
            vint32m1_t mid_m = __riscv_vle32_v_i32m1(row_mid + j, vl);
            vint32m1_t mid_r = __riscv_vle32_v_i32m1(row_mid + (j + 1), vl);

            vint32m1_t down_l = __riscv_vle32_v_i32m1(row_down + (j - 1), vl);
            vint32m1_t down_m = __riscv_vle32_v_i32m1(row_down + j, vl);
            vint32m1_t down_r = __riscv_vle32_v_i32m1(row_down + (j + 1), vl);

            vint32m1_t cross_h = __riscv_vadd_vv_i32m1(mid_l, mid_m, vl);
            cross_h = __riscv_vadd_vv_i32m1(cross_h, mid_r, vl);

            vint32m1_t cross_v = __riscv_vadd_vv_i32m1(up_m, mid_m, vl);
            cross_v = __riscv_vadd_vv_i32m1(cross_v, down_m, vl);

            vint32m1_t ring_sum = __riscv_vadd_vv_i32m1(up_l, up_m, vl);
            ring_sum = __riscv_vadd_vv_i32m1(ring_sum, up_r, vl);
            ring_sum = __riscv_vadd_vv_i32m1(ring_sum, mid_l, vl);
            ring_sum = __riscv_vadd_vv_i32m1(ring_sum, mid_r, vl);
            ring_sum = __riscv_vadd_vv_i32m1(ring_sum, down_l, vl);
            ring_sum = __riscv_vadd_vv_i32m1(ring_sum, down_m, vl);
            ring_sum = __riscv_vadd_vv_i32m1(ring_sum, down_r, vl);

            vbool32_t hneg_m = __riscv_vmslt_vx_i32m1_b32(cross_h, 0, vl);
            vbool32_t vneg_m = __riscv_vmslt_vx_i32m1_b32(cross_v, 0, vl);

            vint32m1_t hneg = __riscv_vneg_v_i32m1(cross_h, vl);
            vint32m1_t vneg = __riscv_vneg_v_i32m1(cross_v, vl);

            vint32m1_t a = __riscv_vmerge_vvm_i32m1(cross_h, hneg, hneg_m, vl);
            vint32m1_t bvec = __riscv_vmerge_vvm_i32m1(cross_v, vneg, vneg_m, vl);

            vbool32_t m = __riscv_vmsne_vx_i32m1_b32(bvec, 0, vl);
            while (__riscv_vfirst_m_b32(m, vl) >= 0) {
                vint32m1_t r = __riscv_vrem_vv_i32m1_m(m, a, bvec, vl);
                a = __riscv_vmerge_vvm_i32m1(a, bvec, m, vl);
                bvec = __riscv_vmerge_vvm_i32m1(bvec, r, m, vl);
                m = __riscv_vmsne_vx_i32m1_b32(bvec, 0, vl);
            }

            vint32m1_t div8 = __riscv_vdiv_vx_i32m1(ring_sum, 8, vl);
            vint32m1_t outv = __riscv_vadd_vv_i32m1(div8, a, vl);
            __riscv_vse32_v_i32m1(dst + i * stride + j, outv, vl);

            updated += (int)vl;
            j += (int)vl;
        }
        i++;
    }

    return updated;
}

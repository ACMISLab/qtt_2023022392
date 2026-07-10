/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6536
 * Dataset record id: teacher::codenet_1df5c38b935511e4_variant_b::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_1df5c38b935511e4_variant_b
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
int neighborhood_gcd_score(const int *matrix, int rows, int cols, int stride, int *scores) {
    if (matrix == 0 || scores == 0 || rows < 3 || cols < 3 || stride < cols) {
        return 0;
    }

    int r = 1;
    int out_idx = 0;
    while (r < rows - 1) {
        int c = 1;
        while (c < cols - 1) {
            int center = matrix[r * stride + c];
            int north = matrix[(r - 1) * stride + c];
            int south = matrix[(r + 1) * stride + c];
            int west = matrix[r * stride + (c - 1)];
            int east = matrix[r * stride + (c + 1)];

            int cross_diff = (north + south + west + east) - 4 * center;
            if (cross_diff < 0) {
                cross_diff = -cross_diff;
            }

            int diag_sum = matrix[(r - 1) * stride + (c - 1)]
                         + matrix[(r - 1) * stride + (c + 1)]
                         + matrix[(r + 1) * stride + (c - 1)]
                         + matrix[(r + 1) * stride + (c + 1)];
            if (diag_sum < 0) {
                diag_sum = -diag_sum;
            }

            int a = cross_diff;
            int b = diag_sum;
            while (b != 0) {
                int rem = a % b;
                a = b;
                b = rem;
            }

            scores[out_idx] = a;
            out_idx++;
            c++;
        }
        r++;
    }

    return out_idx;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int neighborhood_gcd_score(const int *matrix, int rows, int cols, int stride, int *scores)
{
    if (matrix == 0 || scores == 0 || rows < 3 || cols < 3 || stride < cols) {
        return 0;
    }

    int out_idx = 0;
    for (int r = 1; r < rows - 1; ++r) {
        const int *row_above = matrix + (r - 1) * stride;
        const int *row_curr = matrix + r * stride;
        const int *row_below = matrix + (r + 1) * stride;

        int count = cols - 2;
        for (int i = 0; i < count; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
            int c = 1 + i;

            vint32m1_t v_center = __riscv_vle32_v_i32m1(row_curr + c, vl);
            vint32m1_t v_north = __riscv_vle32_v_i32m1(row_above + c, vl);
            vint32m1_t v_south = __riscv_vle32_v_i32m1(row_below + c, vl);
            vint32m1_t v_west = __riscv_vle32_v_i32m1(row_curr + c - 1, vl);
            vint32m1_t v_east = __riscv_vle32_v_i32m1(row_curr + c + 1, vl);

            vint32m1_t v_nw = __riscv_vle32_v_i32m1(row_above + c - 1, vl);
            vint32m1_t v_ne = __riscv_vle32_v_i32m1(row_above + c + 1, vl);
            vint32m1_t v_sw = __riscv_vle32_v_i32m1(row_below + c - 1, vl);
            vint32m1_t v_se = __riscv_vle32_v_i32m1(row_below + c + 1, vl);

            vint32m1_t v_cross_sum = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(v_north, v_south, vl),
                                                           __riscv_vadd_vv_i32m1(v_west, v_east, vl), vl);
            vint32m1_t v_diag_sum = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(v_nw, v_ne, vl),
                                                          __riscv_vadd_vv_i32m1(v_sw, v_se, vl), vl);

            vint32m1_t v_cross_diff = __riscv_vsub_vv_i32m1(v_cross_sum, __riscv_vsll_vx_i32m1(v_center, 2, vl), vl);
            vbool32_t mcd_neg = __riscv_vmslt_vx_i32m1_b32(v_cross_diff, 0, vl);
            vint32m1_t vcd_abs = __riscv_vmerge_vvm_i32m1(v_cross_diff, __riscv_vneg_v_i32m1(v_cross_diff, vl), mcd_neg, vl);

            vbool32_t mds_neg = __riscv_vmslt_vx_i32m1_b32(v_diag_sum, 0, vl);
            vint32m1_t vds_abs = __riscv_vmerge_vvm_i32m1(v_diag_sum, __riscv_vneg_v_i32m1(v_diag_sum, vl), mds_neg, vl);

            vint32m1_t va = vcd_abs;
            vint32m1_t vb = vds_abs;
            for (;;) {
                vbool32_t mb_nz = __riscv_vmsne_vx_i32m1_b32(vb, 0, vl);
                if (__riscv_vcpop_m_b32(mb_nz, vl) == 0) {
                    break;
                }

                vbool32_t mb_z = __riscv_vmseq_vx_i32m1_b32(vb, 0, vl);
                vint32m1_t vb_safe = __riscv_vmerge_vxm_i32m1(vb, 1, mb_z, vl);
                vint32m1_t vrem = __riscv_vrem_vv_i32m1(va, vb_safe, vl);
                va = __riscv_vmerge_vvm_i32m1(va, vb, mb_nz, vl);
                vb = __riscv_vmerge_vvm_i32m1(vb, vrem, mb_nz, vl);
            }

            __riscv_vse32_v_i32m1(scores + out_idx, va, vl);

            out_idx += (int)vl;
            i += (int)vl;
        }
    }

    return out_idx;
}

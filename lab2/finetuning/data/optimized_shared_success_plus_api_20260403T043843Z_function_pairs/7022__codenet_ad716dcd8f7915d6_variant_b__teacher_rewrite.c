/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7022
 * Dataset record id: teacher::codenet_ad716dcd8f7915d6_variant_b::grounded_direct_v1
 * sample_id: codenet_ad716dcd8f7915d6_variant_b
 * split: val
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
int build_four_digit_transition_heatmap(const int weights[10][10], int base, int heatmap[10][10]) {
    for (int r = 0; r < 10; ++r) {
        for (int c = 0; c < 10; ++c) {
            heatmap[r][c] = 0;
        }
    }

    int max_value = 0;
    for (int d0 = 0; d0 <= 9; ++d0) {
        for (int d1 = 0; d1 <= 9; ++d1) {
            int s01 = base + weights[d0][d1];
            for (int d2 = 0; d2 <= 9; ++d2) {
                int s012 = s01 + weights[d1][d2];
                for (int d3 = 0; d3 <= 9; ++d3) {
                    int total = s012 + weights[d2][d3];
                    int row = (d0 + d2) % 10;
                    int col = (d1 + d3) % 10;
                    int updated = heatmap[row][col] + total;
                    heatmap[row][col] = updated;
                    if (updated > max_value) {
                        max_value = updated;
                    }
                }
            }
        }
    }

    return max_value;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_four_digit_transition_heatmap(const int weights[10][10], int base, int heatmap[10][10])
{
    for (int r = 0; r < 10; ++r) {
        int c = 0;
        while (c < 10) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(10 - c));
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)&heatmap[r][c], vzero, vl);
            c += (int)vl;
        }
    }

    int max_value = 0;

    for (int d0 = 0; d0 <= 9; ++d0) {
        for (int d1 = 0; d1 <= 9; ++d1) {
            int s01 = base + weights[d0][d1];
            int shift = d1;
            for (int d2 = 0; d2 <= 9; ++d2) {
                int s012 = s01 + weights[d1][d2];
                int row = d0 + d2;
                if (row >= 10) row -= 10;

                int *hrow = heatmap[row];
                const int *wrow = weights[d2];

                int len1 = 10 - shift;
                int j = 0;
                while (j < len1) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(len1 - j));
                    vint32m1_t vh = __riscv_vle32_v_i32m1((const int32_t *)(hrow + shift + j), vl);
                    vint32m1_t vw = __riscv_vle32_v_i32m1((const int32_t *)(wrow + j), vl);
                    vint32m1_t vtot = __riscv_vadd_vx_i32m1(vw, s012, vl);
                    vint32m1_t vupd = __riscv_vadd_vv_i32m1(vh, vtot, vl);
                    __riscv_vse32_v_i32m1((int32_t *)(hrow + shift + j), vupd, vl);

                    vint32m1_t vinit = __riscv_vmv_v_x_i32m1(max_value, vl);
                    vint32m1_t vmax = __riscv_vredmax_vs_i32m1_i32m1(vupd, vinit, vl);
                    max_value = __riscv_vmv_x_s_i32m1_i32(vmax);

                    j += (int)vl;
                }

                int len2 = shift;
                int k = 0;
                while (k < len2) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(len2 - k));
                    vint32m1_t vh = __riscv_vle32_v_i32m1((const int32_t *)(hrow + k), vl);
                    vint32m1_t vw = __riscv_vle32_v_i32m1((const int32_t *)(wrow + len1 + k), vl);
                    vint32m1_t vtot = __riscv_vadd_vx_i32m1(vw, s012, vl);
                    vint32m1_t vupd = __riscv_vadd_vv_i32m1(vh, vtot, vl);
                    __riscv_vse32_v_i32m1((int32_t *)(hrow + k), vupd, vl);

                    vint32m1_t vinit = __riscv_vmv_v_x_i32m1(max_value, vl);
                    vint32m1_t vmax = __riscv_vredmax_vs_i32m1_i32m1(vupd, vinit, vl);
                    max_value = __riscv_vmv_x_s_i32m1_i32(vmax);

                    k += (int)vl;
                }
            }
        }
    }

    return max_value;
}

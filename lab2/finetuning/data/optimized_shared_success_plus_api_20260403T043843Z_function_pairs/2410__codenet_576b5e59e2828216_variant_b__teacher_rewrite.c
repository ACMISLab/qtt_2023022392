/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2410
 * Dataset record id: teacher::codenet_576b5e59e2828216_variant_b::grounded_direct_v1
 * sample_id: codenet_576b5e59e2828216_variant_b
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
int neighborhood_common_factor_map(const int *matrix, int rows, int cols, int *factor_map) {
    int i, j, y;
    int total = 0;

    if (rows < 2 || cols < 2) {
        return 0;
    }

    for (i = 0; i < rows - 1; ++i) {
        for (j = 0; j < cols - 1; ++j) {
            int s = matrix[i * cols + j]
                  + matrix[i * cols + (j + 1)]
                  + matrix[(i + 1) * cols + j]
                  + matrix[(i + 1) * cols + (j + 1)];
            int d = matrix[i * cols + j] - matrix[(i + 1) * cols + (j + 1)];
            int x = (s >= 0) ? s : -s;
            int z = (d >= 0) ? d : -d;
            int m = (x < z) ? x : z;
            int cd[64];
            int k = 0;
            int best = 1;

            if (m == 0) {
                best = (x > z) ? x : z;
                if (best == 0) {
                    best = 1;
                }
            } else {
                for (y = 1; y <= m && k < 63; ++y) {
                    if (x % y == 0 && z % y == 0) {
                        cd[k] = y;
                        ++k;
                    }
                }
                cd[k] = 0;

                for (y = 0; cd[y] != 0; ++y) {
                    if (cd[y + 1] == 0) {
                        best = cd[y];
                    }
                }
            }

            factor_map[i * (cols - 1) + j] = best;
            total += best;
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int neighborhood_common_factor_map(const int *matrix, int rows, int cols, int *factor_map)
{
    int total = 0;

    if (rows < 2 || cols < 2) {
        return 0;
    }

    const int out_cols = cols - 1;

    for (int i = 0; i < rows - 1; ++i) {
        const int *row0 = matrix + (size_t)i * (size_t)cols;
        const int *row1 = row0 + cols;
        int *out_row = factor_map + (size_t)i * (size_t)out_cols;

        size_t vlmax = __riscv_vsetvl_e32m1((size_t)out_cols);
        vint32m1_t vrow_sum = __riscv_vmv_v_x_i32m1(0, vlmax);

        for (int j = 0; j < out_cols;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(out_cols - j));

            vint32m1_t v00 = __riscv_vle32_v_i32m1(row0 + j, vl);
            vint32m1_t v01 = __riscv_vle32_v_i32m1(row0 + j + 1, vl);
            vint32m1_t v10 = __riscv_vle32_v_i32m1(row1 + j, vl);
            vint32m1_t v11 = __riscv_vle32_v_i32m1(row1 + j + 1, vl);

            vint32m1_t v0 = __riscv_vadd_vv_i32m1(v00, v01, vl);
            vint32m1_t v1 = __riscv_vadd_vv_i32m1(v10, v11, vl);
            vint32m1_t vs = __riscv_vadd_vv_i32m1(v0, v1, vl);
            vint32m1_t vd = __riscv_vsub_vv_i32m1(v00, v11, vl);

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            vbool32_t mask_s_neg = __riscv_vmslt_vx_i32m1_b32(vs, 0, vl);
            vbool32_t mask_d_neg = __riscv_vmslt_vx_i32m1_b32(vd, 0, vl);
            vint32m1_t vx = __riscv_vmerge_vvm_i32m1(vs, __riscv_vsub_vv_i32m1(vzero, vs, vl), mask_s_neg, vl);
            vint32m1_t vz = __riscv_vmerge_vvm_i32m1(vd, __riscv_vsub_vv_i32m1(vzero, vd, vl), mask_d_neg, vl);

            vint32m1_t vm = __riscv_vmin_vv_i32m1(vx, vz, vl);
            vbool32_t mask_m_zero = __riscv_vmseq_vx_i32m1_b32(vm, 0, vl);
            vbool32_t mask_m_nz = __riscv_vmsne_vx_i32m1_b32(vm, 0, vl);

            vint32m1_t vbest = __riscv_vmv_v_x_i32m1(1, vl);

            vint32m1_t vmax = __riscv_vmax_vv_i32m1(vx, vz, vl);
            vbool32_t mask_vmax_zero = __riscv_vmseq_vx_i32m1_b32(vmax, 0, vl);
            vint32m1_t vmax_or_one = __riscv_vmerge_vxm_i32m1(vmax, 1, mask_vmax_zero, vl);
            vbest = __riscv_vmerge_vvm_i32m1(vbest, vmax_or_one, mask_m_zero, vl);

            vint32m1_t vk = __riscv_vmv_v_x_i32m1(0, vl);
            for (int y = 1;; ++y) {
                vbool32_t mask_y_le_m = __riscv_vmsge_vx_i32m1_b32(vm, y, vl);
                vbool32_t mask_k_lt63 = __riscv_vmslt_vx_i32m1_b32(vk, 63, vl);
                vbool32_t mask_active = __riscv_vmand_mm_b32(mask_m_nz, mask_y_le_m, vl);
                mask_active = __riscv_vmand_mm_b32(mask_active, mask_k_lt63, vl);
                if (__riscv_vcpop_m_b32(mask_active, vl) == 0) {
                    break;
                }

                vint32m1_t remx = __riscv_vrem_vx_i32m1(vx, y, vl);
                vint32m1_t remz = __riscv_vrem_vx_i32m1(vz, y, vl);
                vbool32_t mask_div = __riscv_vmseq_vx_i32m1_b32(remx, 0, vl);
                mask_div = __riscv_vmand_mm_b32(mask_div, __riscv_vmseq_vx_i32m1_b32(remz, 0, vl), vl);
                mask_div = __riscv_vmand_mm_b32(mask_div, mask_active, vl);

                vbest = __riscv_vmerge_vxm_i32m1(vbest, y, mask_div, vl);
                vk = __riscv_vadd_vx_i32m1_m(mask_div, vk, 1, vl);
            }

            __riscv_vse32_v_i32m1(out_row + j, vbest, vl);
            vrow_sum = __riscv_vadd_vv_i32m1(vrow_sum, vbest, vl);
            j += (int)vl;
        }

        __riscv_vsetvl_e32m1(vlmax);
        vint32m1_t vacc0 = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vrow_sum, vacc0, vlmax);
        int sum_buf[1];
        __riscv_vse32_v_i32m1(sum_buf, vsum, 1);
        total += sum_buf[0];
    }

    return total;
}

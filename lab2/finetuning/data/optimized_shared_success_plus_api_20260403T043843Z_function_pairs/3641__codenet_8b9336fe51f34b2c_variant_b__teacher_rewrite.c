/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3641
 * Dataset record id: teacher::codenet_8b9336fe51f34b2c_variant_b::grounded_direct_v1
 * sample_id: codenet_8b9336fe51f34b2c_variant_b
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
int count_active_neighborhoods(const int *flag, int rows, int cols, int stride, int threshold) {
    if (!flag || rows < 3 || cols < 3 || stride < cols) {
        return 0;
    }

    int cnt = 0;
    for (int r = 1; r < rows - 1; ++r) {
        for (int c = 1; c < cols - 1; ++c) {
            int sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                const int *row_ptr = flag + (r + dr) * stride;
                for (int dc = -1; dc <= 1; ++dc) {
                    sum += (row_ptr[c + dc] != 0);
                }
            }
            if (sum >= threshold) {
                ++cnt;
            }
        }
    }

    return cnt;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_active_neighborhoods(const int *flag, int rows, int cols, int stride, int threshold)
{
    if (!flag || rows < 3 || cols < 3 || stride < cols) {
        return 0;
    }

    const int inner_cols = cols - 2;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)inner_cols);

    int cnt = 0;
    for (int r = 1; r < rows - 1; ++r) {
        const int *row_m1 = flag + (r - 1) * stride;
        const int *row_0 = flag + r * stride;
        const int *row_p1 = flag + (r + 1) * stride;

        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        for (int c = 1; c < cols - 1; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

            vint32m1_t v_m1_l = __riscv_vle32_v_i32m1((const int32_t *)(row_m1 + c - 1), vl);
            vint32m1_t v_m1_c = __riscv_vle32_v_i32m1((const int32_t *)(row_m1 + c), vl);
            vint32m1_t v_m1_r = __riscv_vle32_v_i32m1((const int32_t *)(row_m1 + c + 1), vl);

            vint32m1_t v_0_l = __riscv_vle32_v_i32m1((const int32_t *)(row_0 + c - 1), vl);
            vint32m1_t v_0_c = __riscv_vle32_v_i32m1((const int32_t *)(row_0 + c), vl);
            vint32m1_t v_0_r = __riscv_vle32_v_i32m1((const int32_t *)(row_0 + c + 1), vl);

            vint32m1_t v_p1_l = __riscv_vle32_v_i32m1((const int32_t *)(row_p1 + c - 1), vl);
            vint32m1_t v_p1_c = __riscv_vle32_v_i32m1((const int32_t *)(row_p1 + c), vl);
            vint32m1_t v_p1_r = __riscv_vle32_v_i32m1((const int32_t *)(row_p1 + c + 1), vl);

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);

            vbool32_t m_m1_l = __riscv_vmsne_vx_i32m1_b32(v_m1_l, 0, vl);
            vbool32_t m_m1_c = __riscv_vmsne_vx_i32m1_b32(v_m1_c, 0, vl);
            vbool32_t m_m1_r = __riscv_vmsne_vx_i32m1_b32(v_m1_r, 0, vl);
            vbool32_t m_0_l = __riscv_vmsne_vx_i32m1_b32(v_0_l, 0, vl);
            vbool32_t m_0_c = __riscv_vmsne_vx_i32m1_b32(v_0_c, 0, vl);
            vbool32_t m_0_r = __riscv_vmsne_vx_i32m1_b32(v_0_r, 0, vl);
            vbool32_t m_p1_l = __riscv_vmsne_vx_i32m1_b32(v_p1_l, 0, vl);
            vbool32_t m_p1_c = __riscv_vmsne_vx_i32m1_b32(v_p1_c, 0, vl);
            vbool32_t m_p1_r = __riscv_vmsne_vx_i32m1_b32(v_p1_r, 0, vl);

            vint32m1_t vsum = __riscv_vmerge_vxm_i32m1(vzero, 1, m_m1_l, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vmerge_vxm_i32m1(vzero, 1, m_m1_c, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vmerge_vxm_i32m1(vzero, 1, m_m1_r, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vmerge_vxm_i32m1(vzero, 1, m_0_l, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vmerge_vxm_i32m1(vzero, 1, m_0_c, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vmerge_vxm_i32m1(vzero, 1, m_0_r, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vmerge_vxm_i32m1(vzero, 1, m_p1_l, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vmerge_vxm_i32m1(vzero, 1, m_p1_c, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vmerge_vxm_i32m1(vzero, 1, m_p1_r, vl), vl);

            vbool32_t m_ge = __riscv_vmsge_vx_i32m1_b32(vsum, threshold, vl);
            vint32m1_t vcnt = __riscv_vmerge_vxm_i32m1(vzero, 1, m_ge, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, vcnt, vl);

            c += (int)vl;
        }

        vint32m1_t vzero_max = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vrs = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero_max, vlmax);
        int32_t out[1];
        size_t vl1 = __riscv_vsetvl_e32m1((size_t)1);
        __riscv_vse32_v_i32m1(out, vrs, vl1);
        cnt += (int)out[0];
    }

    return cnt;
}

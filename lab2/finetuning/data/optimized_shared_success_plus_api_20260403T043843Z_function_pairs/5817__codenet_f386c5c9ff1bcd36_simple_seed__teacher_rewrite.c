/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5817
 * Dataset record id: teacher::codenet_f386c5c9ff1bcd36_simple_seed::grounded_direct_v1
 * sample_id: codenet_f386c5c9ff1bcd36_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
void update_bounds_simple(int n, const int data[restrict static 5][n], int *restrict lt, int *restrict rt) {
    int i = 0;
    while (i < n) {
        int l = lt[i];
        int r = rt[i];

        while (r <= 4 && data[r][i] == data[2][i]) {
            ++r;
        }
        if (r <= 4) {
            --r;
        }
        if (r == 5) {
            r = 4;
        }
        if (l == -1) {
            l = 0;
        }

        lt[i] = l;
        rt[i] = r;
        ++i;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void update_bounds_simple(int n, const int data[restrict static 5][n], int *restrict lt,
                          int *restrict rt)
{
    if (n <= 0) {
        return;
    }

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t vlt = __riscv_vle32_v_i32m1((const int32_t *)(lt + i), vl);
        vint32m1_t vr = __riscv_vle32_v_i32m1((const int32_t *)(rt + i), vl);

        vint32m1_t v2 = __riscv_vle32_v_i32m1((const int32_t *)(&data[2][i]), vl);
        vint32m1_t v0 = __riscv_vle32_v_i32m1((const int32_t *)(&data[0][i]), vl);
        vint32m1_t v1 = __riscv_vle32_v_i32m1((const int32_t *)(&data[1][i]), vl);
        vint32m1_t v3 = __riscv_vle32_v_i32m1((const int32_t *)(&data[3][i]), vl);
        vint32m1_t v4 = __riscv_vle32_v_i32m1((const int32_t *)(&data[4][i]), vl);

        vbool32_t eq0 = __riscv_vmseq_vv_i32m1_b32(v0, v2, vl);
        vbool32_t eq1 = __riscv_vmseq_vv_i32m1_b32(v1, v2, vl);
        vbool32_t eq3 = __riscv_vmseq_vv_i32m1_b32(v3, v2, vl);
        vbool32_t eq4 = __riscv_vmseq_vv_i32m1_b32(v4, v2, vl);

        for (int step = 0; step < 5; ++step) {
            vbool32_t m0 = __riscv_vmseq_vx_i32m1_b32(vr, 0, vl);
            vbool32_t m1 = __riscv_vmseq_vx_i32m1_b32(vr, 1, vl);
            vbool32_t m2 = __riscv_vmseq_vx_i32m1_b32(vr, 2, vl);
            vbool32_t m3 = __riscv_vmseq_vx_i32m1_b32(vr, 3, vl);
            vbool32_t m4 = __riscv_vmseq_vx_i32m1_b32(vr, 4, vl);

            vbool32_t meq = __riscv_vmand_mm_b32(m0, eq0, vl);
            meq = __riscv_vmor_mm_b32(meq, __riscv_vmand_mm_b32(m1, eq1, vl), vl);
            meq = __riscv_vmor_mm_b32(meq, m2, vl);
            meq = __riscv_vmor_mm_b32(meq, __riscv_vmand_mm_b32(m3, eq3, vl), vl);
            meq = __riscv_vmor_mm_b32(meq, __riscv_vmand_mm_b32(m4, eq4, vl), vl);

            vint32m1_t vr_inc = __riscv_vadd_vx_i32m1(vr, 1, vl);
            vr = __riscv_vmerge_vvm_i32m1(vr, vr_inc, meq, vl);
        }

        vbool32_t m_le4 = __riscv_vmsle_vx_i32m1_b32(vr, 4, vl);
        vint32m1_t vr_dec = __riscv_vadd_vx_i32m1(vr, -1, vl);
        vr = __riscv_vmerge_vvm_i32m1(vr, vr_dec, m_le4, vl);

        vbool32_t m_eq5 = __riscv_vmseq_vx_i32m1_b32(vr, 5, vl);
        vr = __riscv_vmerge_vxm_i32m1(vr, 4, m_eq5, vl);

        vbool32_t m_l = __riscv_vmseq_vx_i32m1_b32(vlt, -1, vl);
        vlt = __riscv_vmerge_vxm_i32m1(vlt, 0, m_l, vl);

        __riscv_vse32_v_i32m1((int32_t *)(lt + i), vlt, vl);
        __riscv_vse32_v_i32m1((int32_t *)(rt + i), vr, vl);

        i += (int)vl;
    }
}

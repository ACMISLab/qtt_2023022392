/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2197
 * Dataset record id: teacher::codenet_4fe82096919ee337_simple_seed::grounded_direct_v1
 * sample_id: codenet_4fe82096919ee337_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: vec1d_int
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
void yoko(int a, int b, int *dp) {
    for (int e = 0; e < b; ++e) {
        int ddf = 0;
        for (int g = 0; g < a; ++g) {
            ddf += (dp[g * b + e] == 1);
        }
        if (ddf > a / 2) {
            for (int g = 0; g < a; ++g) {
                int idx = g * b + e;
                if (dp[idx] == 0 || dp[idx] == 1) {
                    dp[idx] = 1 - dp[idx];
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void yoko(int a, int b, int *dp)
{
    if (a <= 0 || b <= 0) return;

    int32_t *base = (int32_t *)dp;
    const int32_t thresh = a / 2;

    for (int e = 0; e < b; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(b - e));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);

        vint32m1_t vcnt = vzero;
        for (int g = 0; g < a; ++g) {
            const int32_t *rowp = base + (size_t)g * (size_t)b + (size_t)e;
            vint32m1_t vrow = __riscv_vle32_v_i32m1(rowp, vl);
            vbool32_t m_is_one = __riscv_vmseq_vx_i32m1_b32(vrow, (int32_t)1, vl);
            vint32m1_t vinc = __riscv_vmerge_vvm_i32m1(vzero, vone, m_is_one, vl);
            vcnt = __riscv_vadd_vv_i32m1(vcnt, vinc, vl);
        }

        vbool32_t m_toggle = __riscv_vmsgt_vx_i32m1_b32(vcnt, (int32_t)thresh, vl);
        vint32m1_t vtoggle_i32 = __riscv_vmerge_vvm_i32m1(vzero, vone, m_toggle, vl);
        vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vtoggle_i32, vzero, vl);
        int32_t any_toggle = __riscv_vmv_x_s_i32m1_i32(vsum);

        if (any_toggle != 0) {
            for (int g = 0; g < a; ++g) {
                int32_t *rowp = base + (size_t)g * (size_t)b + (size_t)e;
                vint32m1_t vrow = __riscv_vle32_v_i32m1(rowp, vl);

                vbool32_t m_is_zero = __riscv_vmseq_vx_i32m1_b32(vrow, (int32_t)0, vl);
                vbool32_t m_is_one = __riscv_vmseq_vx_i32m1_b32(vrow, (int32_t)1, vl);
                vbool32_t m_01 = __riscv_vmor_mm_b32(m_is_zero, m_is_one, vl);
                vbool32_t m_do = __riscv_vmand_mm_b32(m_toggle, m_01, vl);

                vint32m1_t vflipped = __riscv_vsub_vv_i32m1(vone, vrow, vl);
                vint32m1_t vout = __riscv_vmerge_vvm_i32m1(vrow, vflipped, m_do, vl);
                __riscv_vse32_v_i32m1(rowp, vout, vl);
            }
        }

        e += (int)vl;
    }
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5744
 * Dataset record id: teacher::codenet_ec4414cdc04b6bcd_simple_seed::grounded_direct_v1
 * sample_id: codenet_ec4414cdc04b6bcd_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int month(int y, const int *months, int n){
    int res = 0;
    int gate = (y % 3 != 0);
    for (int i = 0; i < n; ++i) {
        int m = months[i];
        res += gate * (m <= 10 && (m % 2 == 0));
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int month(int y, const int *months, int n)
{
    int gate = (y % 3 != 0);
    if (n <= 0 || gate == 0) {
        return 0;
    }

    const int32_t *p = (const int32_t *)months;

    const size_t vl = __riscv_vsetvlmax_e32m1();
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vl);

    int i = 0;
    while (i < n) {
        const uint32_t rem = (uint32_t)(n - i);
        const vbool32_t m_active = __riscv_vmsltu_vx_u32m1_b32(vid, rem, vl);

        const vint32m1_t v = __riscv_vle32_v_i32m1_m(m_active, p + i, vl);
        const vbool32_t m_le10 = __riscv_vmsle_vx_i32m1_b32(v, 10, vl);

        const vint32m1_t v_and1 = __riscv_vand_vx_i32m1(v, 1, vl);
        const vbool32_t m_even = __riscv_vmseq_vx_i32m1_b32(v_and1, 0, vl);

        vint32m1_t vinc = __riscv_vmerge_vxm_i32m1(vzero, 1, m_active, vl);
        vinc = __riscv_vmerge_vvm_i32m1(vzero, vinc, m_le10, vl);
        vinc = __riscv_vmerge_vvm_i32m1(vzero, vinc, m_even, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vinc, vl);

        i += (int)vl;
    }

    const vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
    return __riscv_vmv_x_s_i32m1_i32(vsum);
}

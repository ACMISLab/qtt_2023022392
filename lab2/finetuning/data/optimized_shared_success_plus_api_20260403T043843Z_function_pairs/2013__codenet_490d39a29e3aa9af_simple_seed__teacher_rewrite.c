/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2013
 * Dataset record id: teacher::codenet_490d39a29e3aa9af_simple_seed::grounded_direct_v1
 * sample_id: codenet_490d39a29e3aa9af_simple_seed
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
int sieve_odd_filter(int *cum, int n) {
    int kept = 0;
    for (int i = 0; i < n; ++i) {
        int keep = (i >= 2) && (cum[i] != 0) && ((i == 2) || ((i & 1) != 0));
        cum[i] = keep;
        kept += keep;
    }
    return kept;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sieve_odd_filter(int *cum, int n)
{
    if (n <= 0) {
        return 0;
    }

    const size_t vl_acc = __riscv_vsetvl_e32m1((size_t)n);
    vuint32m1_t vsum = __riscv_vmv_v_x_u32m1(0, vl_acc);

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vuint32m1_t vval = __riscv_vle32_v_u32m1((const uint32_t *)(cum + i), vl);
        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vindex = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);

        vbool32_t m_ge2 = __riscv_vmsgeu_vx_u32m1_b32(vindex, 2, vl);
        vbool32_t m_eq2 = __riscv_vmseq_vx_u32m1_b32(vindex, 2, vl);
        vbool32_t m_nz = __riscv_vmsne_vx_u32m1_b32(vval, 0, vl);

        vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0, vl);
        vuint32m1_t vone = __riscv_vmv_v_x_u32m1(1, vl);
        vuint32m1_t vge2 = __riscv_vmerge_vvm_u32m1(vzero, vone, m_ge2, vl);
        vuint32m1_t vnz = __riscv_vmerge_vvm_u32m1(vzero, vone, m_nz, vl);

        vuint32m1_t vodd = __riscv_vand_vx_u32m1(vindex, 1, vl);
        vuint32m1_t veq2 = __riscv_vmerge_vvm_u32m1(vzero, vone, m_eq2, vl);
        vuint32m1_t vidx_ok = __riscv_vor_vv_u32m1(vodd, veq2, vl);

        vuint32m1_t vkeep = __riscv_vand_vv_u32m1(vge2, vnz, vl);
        vkeep = __riscv_vand_vv_u32m1(vkeep, vidx_ok, vl);

        __riscv_vse32_v_u32m1((uint32_t *)(cum + i), vkeep, vl);
        vsum = __riscv_vadd_vv_u32m1(vsum, vkeep, vl);

        i += (int)vl;
    }

    vuint32m1_t vacc = __riscv_vmv_v_x_u32m1(0, vl_acc);
    vuint32m1_t vred = __riscv_vredsum_vs_u32m1_u32m1(vsum, vacc, vl_acc);
    return (int)__riscv_vmv_x_s_u32m1_u32(vred);
}

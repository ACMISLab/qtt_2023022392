/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6020
 * Dataset record id: teacher::codenet_30a3b33e4b97fb7e_simple_seed::whitelist_strict_v1
 * sample_id: codenet_30a3b33e4b97fb7e_simple_seed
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
int collect_primes_from_flag(const int *flag, int *prime, int n) {
    int ptr = 0;
    for (int i = 0; i < n; ++i) {
        int keep = (i >= 2) && (flag[i] == 0);
        prime[i] = keep ? i : 0;
        ptr += keep;
    }
    return ptr;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int collect_primes_from_flag(const int *flag, int *prime, int n)
{
    if (n <= 0) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vuint32m1_t vacc = __riscv_vmv_v_x_u32m1(0, vlmax);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t vflag = __riscv_vle32_v_i32m1((const int32_t *)(flag + i), vl);
        vbool32_t m_zero = __riscv_vmseq_vx_i32m1_b32(vflag, 0, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vidx = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
        vbool32_t m_ge2 = __riscv_vmsgeu_vx_u32m1_b32(vidx, 2, vl);
        vbool32_t m_keep = __riscv_vmand_mm_b32(m_zero, m_ge2, vl);

        vuint32m1_t vzero_u = __riscv_vmv_v_x_u32m1(0, vl);
        vuint32m1_t vprime = __riscv_vmerge_vvm_u32m1(vzero_u, vidx, m_keep, vl);
        __riscv_vse32_v_u32m1((uint32_t *)(prime + i), vprime, vl);

        vuint32m1_t vone_u = __riscv_vmv_v_x_u32m1(1, vl);
        vuint32m1_t vkeep = __riscv_vmerge_vvm_u32m1(vzero_u, vone_u, m_keep, vl);
        vacc = __riscv_vadd_vv_u32m1(vacc, vkeep, vl);

        i += (int)vl;
    }

    vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0, 1);
    vuint32m1_t vred = __riscv_vredsum_vs_u32m1_u32m1(vacc, vzero, vlmax);
    return (int)__riscv_vmv_x_s_u32m1_u32(vred);
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4215
 * Dataset record id: teacher::codenet_a1be16c9f28854d8_simple_seed::grounded_direct_v1
 * sample_id: codenet_a1be16c9f28854d8_simple_seed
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
int find_single_positive_index(const int *restrict a, int n) {
    int c = 0, r = -1;
    for (int i = 0; i < n; ++i) {
        int pos = (a[i] > 0);
        c += pos;
        r = pos ? i : r;
    }
    if (c > 1) {
        r = -1;
    }
    return r;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_single_positive_index(const int *restrict a, int n)
{
    if (n <= 0) {
        return -1;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    vuint32m1_t vzero32 = __riscv_vmv_v_x_u32m1(0U, vlmax);
    vuint64m2_t vacc = __riscv_vmv_v_x_u64m2(0ULL, vlmax);

    int i = 0;
    while (i < n) {
        int remaining = n - i;
        int rem = remaining < (int)vlmax ? remaining : (int)vlmax;
        vbool32_t m_active = __riscv_vmsltu_vx_u32m1_b32(vid, (unsigned int)rem, vlmax);
        vbool32_t m_inactive = __riscv_vmnot_m_b32(m_active, vlmax);

        vint32m1_t va = __riscv_vle32_v_i32m1_m(m_active, (const int32_t *)(a + i), vlmax);
        va = __riscv_vmerge_vxm_i32m1(va, 0, m_inactive, vlmax);
        vbool32_t mpos = __riscv_vmsgt_vx_i32m1_b32(va, 0, vlmax);

        vuint32m1_t vidx = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vlmax);
        vuint64m2_t vidx64 = __riscv_vwaddu_vv_u64m2(vidx, vzero32, vlmax);
        vuint64m2_t vhi = __riscv_vsll_vx_u64m2(vidx64, 32, vlmax);
        vuint64m2_t vpack = __riscv_vadd_vx_u64m2(vhi, 1ULL, vlmax);

        vuint64m2_t vsel = __riscv_vmv_v_x_u64m2(0ULL, vlmax);
        vsel = __riscv_vmerge_vvm_u64m2(vsel, vpack, mpos, vlmax);
        vacc = __riscv_vadd_vv_u64m2(vacc, vsel, vlmax);

        i += rem;
    }

    size_t vl1_64 = __riscv_vsetvl_e64m1((size_t)1);
    vuint64m1_t vzero64 = __riscv_vmv_v_x_u64m1(0ULL, vl1_64);
    vuint64m1_t vred = __riscv_vredsum_vs_u64m2_u64m1(vacc, vzero64, vlmax);
    uint64_t packed = __riscv_vmv_x_s_u64m1_u64(vred);

    uint32_t count = (uint32_t)packed;
    uint32_t idxsum = (uint32_t)(packed >> 32);
    if (count == 1U) {
        return (int)idxsum;
    }
    return -1;
}

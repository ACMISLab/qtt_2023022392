/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4939
 * Dataset record id: teacher::codenet_c14512f315b0cdce_simple_seed::grounded_direct_v1
 * sample_id: codenet_c14512f315b0cdce_simple_seed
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
_Bool check_swap_equal_sum(const int *restrict m, int mite, int mpos, const int *restrict n, int nite, int npos) {
    int TaroSum = 0;
    int HanakoSum = 0;

    for (int i = 0; i < nite; ++i) {
        TaroSum += (i != npos) ? n[i] : m[mpos];
    }
    for (int i = 0; i < mite; ++i) {
        HanakoSum += (i != mpos) ? m[i] : n[npos];
    }

    return TaroSum == HanakoSum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
_Bool check_swap_equal_sum(const int *restrict m, int mite, int mpos, const int *restrict n, int nite, int npos)
{
    int sum_n = 0;
    int sum_m = 0;

    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    if (nite > 0) {
        vint32m1_t vacc = vzero;
        int i = 0;
        while (i < nite) {
            const int rem = nite - i;
            const size_t vl = ((size_t)rem < vlmax) ? (size_t)rem : vlmax;
            const int32_t *base = (const int32_t *)(n + i);
            if (vl == vlmax) {
                const vint32m1_t v = __riscv_vle32_v_i32m1(base, vlmax);
                vacc = __riscv_vadd_vv_i32m1(vacc, v, vlmax);
            } else {
                const vbool32_t m_active =
                    __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)vl, vlmax);
                vint32m1_t v = __riscv_vle32_v_i32m1_m(m_active, base, vlmax);
                v = __riscv_vmerge_vvm_i32m1(vzero, v, m_active, vlmax);
                vacc = __riscv_vadd_vv_i32m1(vacc, v, vlmax);
            }
            i += (int)vl;
        }

        const vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        sum_n = __riscv_vmv_x_s_i32m1_i32(vred);
    }

    if (mite > 0) {
        vint32m1_t vacc = vzero;
        int i = 0;
        while (i < mite) {
            const int rem = mite - i;
            const size_t vl = ((size_t)rem < vlmax) ? (size_t)rem : vlmax;
            const int32_t *base = (const int32_t *)(m + i);
            if (vl == vlmax) {
                const vint32m1_t v = __riscv_vle32_v_i32m1(base, vlmax);
                vacc = __riscv_vadd_vv_i32m1(vacc, v, vlmax);
            } else {
                const vbool32_t m_active =
                    __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)vl, vlmax);
                vint32m1_t v = __riscv_vle32_v_i32m1_m(m_active, base, vlmax);
                v = __riscv_vmerge_vvm_i32m1(vzero, v, m_active, vlmax);
                vacc = __riscv_vadd_vv_i32m1(vacc, v, vlmax);
            }
            i += (int)vl;
        }

        const vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        sum_m = __riscv_vmv_x_s_i32m1_i32(vred);
    }

    int TaroSum = sum_n;
    int HanakoSum = sum_m;

    if (0 <= npos && npos < nite) {
        TaroSum = TaroSum - n[npos] + m[mpos];
    }
    if (0 <= mpos && mpos < mite) {
        HanakoSum = HanakoSum - m[mpos] + n[npos];
    }

    return TaroSum == HanakoSum;
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6320
 * Dataset record id: teacher::codenet_37a3494ba64fa8a7_variant_a::skeleton_first_v1
 * sample_id: codenet_37a3494ba64fa8a7_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
long long reduce_strided_falling_terms(const int *arr, int n, int order, int stride, long long clamp)
{
    if (arr == 0 || n <= 0 || order <= 0 || stride <= 0) {
        return 0;
    }
    if (clamp < 0) {
        clamp = -clamp;
    }

    long long total = 0;
    for (int i = 0; i < n; i += stride) {
        int x = *(arr + i);
        if (x < order) {
            continue;
        }

        long long term = 1;
        for (int k = 0; k < order; ++k) {
            term *= (long long)(x - k);
            if (clamp > 0 && term > clamp) {
                term = clamp;
                break;
            }
        }

        if ((x & 1) == 0) {
            total += term;
        } else {
            total -= term / 2;
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long reduce_strided_falling_terms(const int *arr, int n, int order, int stride, long long clamp)
{
    if (arr == 0 || n <= 0 || order <= 0 || stride <= 0) {
        return 0;
    }
    if (clamp < 0) {
        clamp = -clamp;
    }

    const int count = (n + stride - 1) / stride;
    size_t vlmax = __riscv_vsetvl_e64m2((size_t)count);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);

    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    const vint64m2_t vzero64 = __riscv_vmv_v_x_i64m2(0, vlmax);
    const vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t vone32 = __riscv_vmv_v_x_i32m1(1, vlmax);

    vint64m2_t vacc = vzero64;

    for (int i = 0; i < n; i += (int)((long long)vlmax * (long long)stride)) {
        int remaining = (n - i + stride - 1) / stride;
        vbool32_t m_tail = __riscv_vmsltu_vx_u32m1_b32(vid, (unsigned)remaining, vlmax);

        vint32m1_t x32 = __riscv_vlse32_v_i32m1_m(m_tail, (const int32_t *)(arr + i), byte_stride, vlmax);
        vbool32_t m_ge = __riscv_vmsge_vx_i32m1_b32(x32, order, vlmax);
        vbool32_t m_active = __riscv_vmand_mm_b32(m_tail, m_ge, vlmax);

        vint64m2_t x64 = __riscv_vsext_vf2_i64m2(x32, vlmax);

        vint64m2_t vterm = vzero64;
        vterm = __riscv_vmerge_vxm_i64m2(vterm, (int64_t)1, m_active, vlmax);
        vbool32_t m_run = m_active;

        for (int k = 0; k < order; ++k) {
            if (clamp > 0) {
                long first = __riscv_vfirst_m_b32(m_run, vlmax);
                if (first < 0) {
                    break;
                }
            }

            vint64m2_t vfac = __riscv_vsub_vx_i64m2(x64, (int64_t)k, vlmax);
            vterm = __riscv_vmul_vv_i64m2_m(m_run, vterm, vfac, vlmax);

            if (clamp > 0) {
                vbool32_t m_over = __riscv_vmsgt_vx_i64m2_b32(vterm, clamp, vlmax);
                m_over = __riscv_vmand_mm_b32(m_over, m_run, vlmax);
                vterm = __riscv_vmerge_vxm_i64m2(vterm, (int64_t)clamp, m_over, vlmax);
                m_run = __riscv_vmand_mm_b32(m_run, __riscv_vmnot_m_b32(m_over, vlmax), vlmax);
            }
        }

        vint32m1_t xand1 = __riscv_vand_vv_i32m1(x32, vone32, vlmax);
        vbool32_t m_even = __riscv_vmseq_vv_i32m1_b32(xand1, vzero32, vlmax);

        vint64m2_t vhalf = __riscv_vsra_vx_i64m2(vterm, 1, vlmax);
        vint64m2_t vneghalf = __riscv_vsub_vv_i64m2(vzero64, vhalf, vlmax);
        vint64m2_t vcontrib = __riscv_vmerge_vvm_i64m2(vneghalf, vterm, m_even, vlmax);
        vcontrib = __riscv_vmerge_vxm_i64m2(vcontrib, (int64_t)0, __riscv_vmnot_m_b32(m_active, vlmax), vlmax);

        vacc = __riscv_vadd_vv_i64m2_m(m_tail, vacc, vcontrib, vlmax);
    }

    vint64m1_t vzero64m1 = __riscv_vmv_v_x_i64m1(0, vlmax);
    vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero64m1, vlmax);
    long long total = 0;
    __riscv_vse64_v_i64m1((int64_t *)&total, vsum, 1);
    return total;
}

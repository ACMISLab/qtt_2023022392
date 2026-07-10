/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3871
 * Dataset record id: teacher::codenet_93faf98e757fb2c3_variant_a::grounded_direct_v1
 * sample_id: codenet_93faf98e757fb2c3_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int stride_digit_mirror_reduce(const int *src, int n, int stride) {
    if (src == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int i = 0;
    int acc = 0;
    while (i < n) {
        int value = src[i * stride];
        long long magnitude = (long long)value;
        if (magnitude < 0) {
            magnitude = -magnitude;
        }

        long long tmp = magnitude;
        long long reversed = 0;
        while (tmp != 0) {
            reversed = reversed * 10 + (tmp % 10);
            tmp /= 10;
        }

        if (reversed == magnitude) {
            acc += value;
        } else if ((value & 1) == 0) {
            acc += value / 2;
        } else {
            acc -= 1;
        }

        i++;
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_digit_mirror_reduce(const int *src, int n, int stride)
{
    if (src == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    const int32_t *base = (const int32_t *)(const void *)src;
    size_t n_u = (size_t)n;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m1(n_u);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2((int64_t)0, vlmax);

    size_t i = 0;
    for (; i + vlmax <= n_u; i += vlmax) {
        size_t vl = vlmax;
        vint32m1_t vs = __riscv_vlse32_v_i32m1(base + (ptrdiff_t)i * (ptrdiff_t)stride, byte_stride, vl);

        vint64m2_t v64 = __riscv_vsext_vf2_i64m2(vs, vl);
        vbool32_t mneg = __riscv_vmslt_vx_i64m2_b32(v64, 0, vl);
        vint64m2_t vneg = __riscv_vneg_v_i64m2(v64, vl);
        vint64m2_t vmag = __riscv_vmerge_vvm_i64m2(v64, vneg, mneg, vl);

        vint64m2_t vtmp = vmag;
        vint64m2_t vrev = __riscv_vmv_v_x_i64m2((int64_t)0, vl);
        const vint64m2_t vten = __riscv_vmv_v_x_i64m2((int64_t)10, vl);

        for (int iter = 0; iter < 10; ++iter) {
            vbool32_t m_has = __riscv_vmnot_m_b32(__riscv_vmslt_vx_i64m2_b32(vtmp, (int64_t)1, vl), vl);
            vint64m2_t vdig = __riscv_vrem_vx_i64m2(vtmp, (int64_t)10, vl);
            vint64m2_t vrev_new =
                __riscv_vadd_vv_i64m2(__riscv_vmul_vx_i64m2(vrev, (int64_t)10, vl), vdig, vl);
            vrev = __riscv_vmerge_vvm_i64m2(vrev, vrev_new, m_has, vl);
            vint64m2_t vtmp_new = __riscv_vdiv_vv_i64m2(vtmp, vten, vl);
            vtmp = __riscv_vmerge_vvm_i64m2(vtmp, vtmp_new, m_has, vl);
        }

        vbool32_t m_pal = __riscv_vmseq_vv_i64m2_b32(vrev, vmag, vl);
        vint32m1_t vand1 = __riscv_vand_vx_i32m1(vs, 1, vl);
        vbool32_t m_even = __riscv_vmseq_vx_i32m1_b32(vand1, 0, vl);
        vbool32_t m_even_not_pal = __riscv_vmand_mm_b32(m_even, __riscv_vmnot_m_b32(m_pal, vl), vl);

        vint32m1_t vminus1 = __riscv_vmv_v_x_i32m1(-1, vl);
        vint32m1_t vhalf = __riscv_vsra_vx_i32m1(vs, 1, vl);
        vint32m1_t vcontrib = __riscv_vmerge_vvm_i32m1(vminus1, vhalf, m_even_not_pal, vl);
        vcontrib = __riscv_vmerge_vvm_i32m1(vcontrib, vs, m_pal, vl);

        vacc = __riscv_vadd_vv_i64m2(vacc, __riscv_vsext_vf2_i64m2(vcontrib, vl), vl);
    }

    if (i < n_u) {
        size_t vl = __riscv_vsetvl_e32m1(n_u - i);
        vint32m1_t vs = __riscv_vlse32_v_i32m1(base + (ptrdiff_t)i * (ptrdiff_t)stride, byte_stride, vl);

        vint64m2_t v64 = __riscv_vsext_vf2_i64m2(vs, vl);
        vbool32_t mneg = __riscv_vmslt_vx_i64m2_b32(v64, 0, vl);
        vint64m2_t vneg = __riscv_vneg_v_i64m2(v64, vl);
        vint64m2_t vmag = __riscv_vmerge_vvm_i64m2(v64, vneg, mneg, vl);

        vint64m2_t vtmp = vmag;
        vint64m2_t vrev = __riscv_vmv_v_x_i64m2((int64_t)0, vl);
        const vint64m2_t vten = __riscv_vmv_v_x_i64m2((int64_t)10, vl);

        for (int iter = 0; iter < 10; ++iter) {
            vbool32_t m_has = __riscv_vmnot_m_b32(__riscv_vmslt_vx_i64m2_b32(vtmp, (int64_t)1, vl), vl);
            vint64m2_t vdig = __riscv_vrem_vx_i64m2(vtmp, (int64_t)10, vl);
            vint64m2_t vrev_new =
                __riscv_vadd_vv_i64m2(__riscv_vmul_vx_i64m2(vrev, (int64_t)10, vl), vdig, vl);
            vrev = __riscv_vmerge_vvm_i64m2(vrev, vrev_new, m_has, vl);
            vint64m2_t vtmp_new = __riscv_vdiv_vv_i64m2(vtmp, vten, vl);
            vtmp = __riscv_vmerge_vvm_i64m2(vtmp, vtmp_new, m_has, vl);
        }

        vbool32_t m_pal = __riscv_vmseq_vv_i64m2_b32(vrev, vmag, vl);
        vint32m1_t vand1 = __riscv_vand_vx_i32m1(vs, 1, vl);
        vbool32_t m_even = __riscv_vmseq_vx_i32m1_b32(vand1, 0, vl);
        vbool32_t m_even_not_pal = __riscv_vmand_mm_b32(m_even, __riscv_vmnot_m_b32(m_pal, vl), vl);

        vint32m1_t vminus1 = __riscv_vmv_v_x_i32m1(-1, vl);
        vint32m1_t vhalf = __riscv_vsra_vx_i32m1(vs, 1, vl);
        vint32m1_t vcontrib = __riscv_vmerge_vvm_i32m1(vminus1, vhalf, m_even_not_pal, vl);
        vcontrib = __riscv_vmerge_vvm_i32m1(vcontrib, vs, m_pal, vl);

        vacc = __riscv_vadd_vv_i64m2(vacc, __riscv_vsext_vf2_i64m2(vcontrib, vl), vl);
    }

    vint64m1_t vzero = __riscv_vmv_v_x_i64m1((int64_t)0, 1);
    vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vlmax);
    return (int)__riscv_vmv_x_s_i64m1_i64(red);
}

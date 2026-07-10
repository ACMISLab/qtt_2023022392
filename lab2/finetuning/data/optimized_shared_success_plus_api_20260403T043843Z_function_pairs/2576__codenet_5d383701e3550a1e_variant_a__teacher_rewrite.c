/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2576
 * Dataset record id: teacher::codenet_5d383701e3550a1e_variant_a::grounded_direct_v1
 * sample_id: codenet_5d383701e3550a1e_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int reduce_strided_prime_delta(const int *arr, int n, int stride, int base) {
    if (arr == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int total = 0;
    for (int idx = 0; idx < n; idx += stride) {
        int v = arr[idx];
        if (v < 2) {
            continue;
        }

        int is_prime = 1;
        for (int d = 2; (long long)d * (long long)d <= (long long)v; ++d) {
            if (v % d == 0) {
                is_prime = 0;
                break;
            }
        }

        if (is_prime) {
            total += (v > base) ? (v - base) : 1;
        } else if (((idx / stride) & 1) != 0) {
            total -= (v & 3);
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_strided_prime_delta(const int *arr, int n, int stride, int base)
{
    if (arr == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int count = (n + stride - 1) / stride;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
        const int *base_ptr = arr + (ptrdiff_t)i * (ptrdiff_t)stride;
        vint32m1_t v = __riscv_vlse32_v_i32m1(base_ptr, byte_stride, vl);

        vbool32_t m_ge2 = __riscv_vmsge_vx_i32m1_b32(v, 2, vl);
        vbool32_t m_eq2 = __riscv_vmseq_vx_i32m1_b32(v, 2, vl);

        vint32m1_t vpar = __riscv_vand_vx_i32m1(v, 1, vl);
        vbool32_t m_even = __riscv_vmseq_vx_i32m1_b32(vpar, 0, vl);
        vbool32_t m_odd = __riscv_vmnot_m_b32(m_even, vl);

        vbool32_t m_prime = __riscv_vmand_mm_b32(m_ge2, __riscv_vmor_mm_b32(m_eq2, m_odd, vl), vl);

        vfloat64m2_t v_d = __riscv_vfwcvt_f_x_v_f64m2(v, vl);
        vfloat64m2_t vsqrt = __riscv_vfsqrt_v_f64m2(v_d, vl);

        for (int div = 3; ; div += 2) {
            vfloat64m2_t vdiv = __riscv_vfmv_v_f_f64m2((double)div, vl);
            vbool32_t m_le = __riscv_vmfle_vv_f64m2_b32(vdiv, vsqrt, vl);
            vbool32_t m_check = __riscv_vmand_mm_b32(m_prime, m_le, vl);
            if (__riscv_vfirst_m_b32(m_check, vl) < 0) break;

            vint32m1_t vrem = __riscv_vrem_vx_i32m1(v, div, vl);
            vbool32_t m_nz = __riscv_vmsne_vx_i32m1_b32(vrem, 0, vl);
            vbool32_t m_keep = __riscv_vmor_mm_b32(m_nz, __riscv_vmnot_m_b32(m_check, vl), vl);
            m_prime = __riscv_vmand_mm_b32(m_prime, m_keep, vl);
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);

        vbool32_t m_gt_base = __riscv_vmsgt_vx_i32m1_b32(v, base, vl);
        vint32m1_t vdiff = __riscv_vsub_vx_i32m1(v, base, vl);
        vint32m1_t vprime_delta = __riscv_vmerge_vvm_i32m1(vone, vdiff, m_gt_base, vl);
        vint32m1_t vprime_contrib = __riscv_vmerge_vvm_i32m1(vzero, vprime_delta, m_prime, vl);

        vbool32_t m_comp = __riscv_vmand_mm_b32(m_ge2, __riscv_vmnot_m_b32(m_prime, vl), vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vk = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
        vbool32_t m_odd_k =
            __riscv_vmsne_vx_u32m1_b32(__riscv_vand_vx_u32m1(vk, 1, vl), 0, vl);

        vbool32_t m_comp_odd = __riscv_vmand_mm_b32(m_comp, m_odd_k, vl);
        vint32m1_t vlow2 = __riscv_vand_vx_i32m1(v, 3, vl);
        vint32m1_t vneg = __riscv_vrsub_vx_i32m1(vlow2, 0, vl);
        vint32m1_t vcomp_contrib = __riscv_vmerge_vvm_i32m1(vzero, vneg, m_comp_odd, vl);

        vint32m1_t vchunk = __riscv_vadd_vv_i32m1(vprime_contrib, vcomp_contrib, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vchunk, vl);

        i += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int total;
    __riscv_vse32_v_i32m1((int32_t *)&total, red, 1);
    return total;
}

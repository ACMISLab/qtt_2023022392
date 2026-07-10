/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4249
 * Dataset record id: teacher::codenet_a33c1508be27ec71_variant_a::grounded_direct_v1
 * sample_id: codenet_a33c1508be27ec71_variant_a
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
int stride_digit_reduce(const int *arr, int n, int stride, int threshold) {
    if (!arr || n <= 0 || stride <= 0) {
        return 0;
    }

    int idx = 0;
    int acc = 0;

    while (idx < n) {
        long long v = arr[idx];
        long long t = (v < 0) ? -v : v;
        int digits = 1;

        while (t >= 10) {
            t /= 10;
            ++digits;
        }

        if (digits >= threshold) {
            acc += (int)(v / digits);
        } else if (((idx / stride) & 1) != 0) {
            acc -= (int)(v + digits);
        } else {
            acc += digits;
        }

        idx += stride;
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_digit_reduce(const int *arr, int n, int stride, int threshold)
{
    if (!arr || n <= 0 || stride <= 0) {
        return 0;
    }

    int count = 1 + (n - 1) / stride;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < count;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));

        vint32m1_t v = __riscv_vlse32_v_i32m1(arr + (long)i * (long)stride, byte_stride, vl);

        vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(v, 0, vl);
        vint32m1_t vneg = __riscv_vneg_v_i32m1(v, vl);
        vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(v, vneg, mneg, vl);
        vuint32m1_t uabs = __riscv_vreinterpret_v_i32m1_u32m1(vabs);

        vint32m1_t digits = __riscv_vmv_v_x_i32m1(1, vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);

        vbool32_t m;
        m = __riscv_vmsgeu_vx_u32m1_b32(uabs, 10u, vl);
        digits = __riscv_vadd_vv_i32m1(digits, __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl), vl);
        m = __riscv_vmsgeu_vx_u32m1_b32(uabs, 100u, vl);
        digits = __riscv_vadd_vv_i32m1(digits, __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl), vl);
        m = __riscv_vmsgeu_vx_u32m1_b32(uabs, 1000u, vl);
        digits = __riscv_vadd_vv_i32m1(digits, __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl), vl);
        m = __riscv_vmsgeu_vx_u32m1_b32(uabs, 10000u, vl);
        digits = __riscv_vadd_vv_i32m1(digits, __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl), vl);
        m = __riscv_vmsgeu_vx_u32m1_b32(uabs, 100000u, vl);
        digits = __riscv_vadd_vv_i32m1(digits, __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl), vl);
        m = __riscv_vmsgeu_vx_u32m1_b32(uabs, 1000000u, vl);
        digits = __riscv_vadd_vv_i32m1(digits, __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl), vl);
        m = __riscv_vmsgeu_vx_u32m1_b32(uabs, 10000000u, vl);
        digits = __riscv_vadd_vv_i32m1(digits, __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl), vl);
        m = __riscv_vmsgeu_vx_u32m1_b32(uabs, 100000000u, vl);
        digits = __riscv_vadd_vv_i32m1(digits, __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl), vl);
        m = __riscv_vmsgeu_vx_u32m1_b32(uabs, 1000000000u, vl);
        digits = __riscv_vadd_vv_i32m1(digits, __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl), vl);

        vbool32_t m_ge = __riscv_vmsge_vx_i32m1_b32(digits, threshold, vl);
        vbool32_t m_lt = __riscv_vmnot_m_b32(m_ge, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vtrip = __riscv_vadd_vx_u32m1(vid, (unsigned)i, vl);
        vuint32m1_t vbit = __riscv_vand_vx_u32m1(vtrip, 1u, vl);
        vbool32_t modd = __riscv_vmsne_vx_u32m1_b32(vbit, 0u, vl);

        vbool32_t m_odd_lt = __riscv_vmand_mm_b32(m_lt, modd, vl);

        vint32m1_t term_div = __riscv_vdiv_vv_i32m1(v, digits, vl);
        vint32m1_t term_neg = __riscv_vneg_v_i32m1(__riscv_vadd_vv_i32m1(v, digits, vl), vl);

        vint32m1_t contrib = digits;
        contrib = __riscv_vmerge_vvm_i32m1(contrib, term_neg, m_odd_lt, vl);
        contrib = __riscv_vmerge_vvm_i32m1(contrib, term_div, m_ge, vl);

        vacc = __riscv_vadd_vv_i32m1(vacc, contrib, vl);

        i += (int)vl;
    }

    vint32m1_t vzero2 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero2, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vsum);
}

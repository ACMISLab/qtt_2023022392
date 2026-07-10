/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4884
 * Dataset record id: teacher::codenet_bf4346662e032c62_variant_a::grounded_direct_v1
 * sample_id: codenet_bf4346662e032c62_variant_a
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
int strided_conditional_power_reduce(const int *arr, int n, int stride, int modulus, int seed) {
    if (arr == 0 || n <= 0 || stride <= 0 || modulus <= 1) {
        return 0;
    }

    int idx = 0;
    int step = 0;
    int base = seed % modulus;
    long long acc = 0;

    if (base < 0) {
        base += modulus;
    }
    if (base == 0) {
        base = 1;
    }

    while (idx < n) {
        int v = arr[idx];
        long long abs_v = (v < 0) ? -(long long)v : (long long)v;
        unsigned int exp = (unsigned int)(abs_v + (long long)(step + 1));
        int weight = 1 % modulus;
        int factor = base;

        while (exp > 0U) {
            if (exp & 1U) {
                weight = (int)(((long long)weight * factor) % modulus);
            }
            factor = (int)(((long long)factor * factor) % modulus);
            exp >>= 1U;
        }

        int vm = v % modulus;
        if (vm < 0) {
            vm += modulus;
        }

        int term = (int)(((long long)vm * weight) % modulus);
        if ((step & 1) && term != 0) {
            acc += (long long)modulus - term;
        } else {
            acc += term;
        }
        if (acc >= modulus) {
            acc %= modulus;
        }

        base += 2 + (vm & 1);
        base %= modulus;
        if (base == 0) {
            base = 1;
        }

        idx += stride;
        step++;
    }

    return (int)(acc % modulus);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int strided_conditional_power_reduce(const int *arr, int n, int stride, int modulus, int seed)
{
    if (arr == 0 || n <= 0 || stride <= 0 || modulus <= 1) {
        return 0;
    }

    int base = seed % modulus;
    if (base < 0) {
        base += modulus;
    }
    if (base == 0) {
        base = 1;
    }

    int count = 1 + (n - 1) / stride;
    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    int32_t base_buf[vlmax];
    int32_t vm_buf[vlmax];
    uint32_t exp_buf[vlmax];

    int step_base = 0;
    for (int i = 0; i < count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));

        for (size_t lane = 0; lane < vl; ++lane) {
            const int v = arr[(i + (int)lane) * stride];
            const int vsign = v >> 31;
            const uint32_t abs_u = (uint32_t)((v ^ vsign) - vsign);
            exp_buf[lane] = abs_u + (uint32_t)(step_base + (int)lane + 1);

            int vm = v % modulus;
            if (vm < 0) {
                vm += modulus;
            }
            vm_buf[lane] = (int32_t)vm;
            base_buf[lane] = (int32_t)base;

            base += 2 + (vm & 1);
            base %= modulus;
            if (base == 0) {
                base = 1;
            }
        }

        const vint32m1_t vbase = __riscv_vle32_v_i32m1((const int32_t *)base_buf, vl);
        const vint32m1_t vvm = __riscv_vle32_v_i32m1((const int32_t *)vm_buf, vl);
        vuint32m1_t vexp = __riscv_vle32_v_u32m1((const uint32_t *)exp_buf, vl);

        vint32m1_t vweight = __riscv_vmv_v_x_i32m1(1, vl);
        vint32m1_t vfactor = vbase;

        vbool32_t m_active = __riscv_vmsne_vx_u32m1_b32(vexp, 0u, vl);
        while (__riscv_vcpop_m_b32(m_active, vl) != 0u) {
            const vuint32m1_t vlsb = __riscv_vand_vx_u32m1(vexp, 1u, vl);
            const vbool32_t m_lsb = __riscv_vmsne_vx_u32m1_b32(vlsb, 0u, vl);
            const vbool32_t m_do = __riscv_vmand_mm_b32(m_active, m_lsb, vl);

            vint64m2_t prod_w = __riscv_vwmul_vv_i64m2(vweight, vfactor, vl);
            prod_w = __riscv_vrem_vx_i64m2(prod_w, (int64_t)modulus, vl);
            const vint32m1_t vprod_w = __riscv_vnclip_wx_i32m1(prod_w, 0, 0, vl);
            vweight = __riscv_vmerge_vvm_i32m1(vweight, vprod_w, m_do, vl);

            vint64m2_t prod_f = __riscv_vwmul_vv_i64m2(vfactor, vfactor, vl);
            prod_f = __riscv_vrem_vx_i64m2(prod_f, (int64_t)modulus, vl);
            const vint32m1_t vprod_f = __riscv_vnclip_wx_i32m1(prod_f, 0, 0, vl);
            vfactor = __riscv_vmerge_vvm_i32m1(vfactor, vprod_f, m_active, vl);

            const vuint32m1_t vexp_shift = __riscv_vsrl_vx_u32m1(vexp, 1u, vl);
            vexp = __riscv_vmerge_vvm_u32m1(vexp, vexp_shift, m_active, vl);

            m_active = __riscv_vmsne_vx_u32m1_b32(vexp, 0u, vl);
        }

        vint64m2_t prod_t = __riscv_vwmul_vv_i64m2(vvm, vweight, vl);
        prod_t = __riscv_vrem_vx_i64m2(prod_t, (int64_t)modulus, vl);
        const vint32m1_t vterm = __riscv_vnclip_wx_i32m1(prod_t, 0, 0, vl);

        const vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        const vuint32m1_t vstep = __riscv_vadd_vx_u32m1(vid, (uint32_t)step_base, vl);
        const vbool32_t m_step_odd =
            __riscv_vmsne_vx_u32m1_b32(__riscv_vand_vx_u32m1(vstep, 1u, vl), 0u, vl);

        const vbool32_t m_term_nz = __riscv_vmsne_vx_i32m1_b32(vterm, 0, vl);
        const vbool32_t m_adj = __riscv_vmand_mm_b32(m_step_odd, m_term_nz, vl);

        const vint32m1_t vmod = __riscv_vmv_v_x_i32m1(modulus, vl);
        const vint32m1_t vsub = __riscv_vsub_vv_i32m1(vmod, vterm, vl);
        const vint32m1_t vcontrib = __riscv_vmerge_vvm_i32m1(vterm, vsub, m_adj, vl);

        const vint64m2_t vcontrib64 = __riscv_vwcvt_x_x_v_i64m2(vcontrib, vl);
        vacc = __riscv_vadd_vv_i64m2(vacc, vcontrib64, vl);
        vacc = __riscv_vrem_vx_i64m2(vacc, (int64_t)modulus, vlmax);

        step_base += (int)vl;
        i += (int)vl;
    }

    const vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(vacc, __riscv_vmv_v_x_i64m1(0, 1), vlmax);
    const long long acc = __riscv_vmv_x_s_i64m1_i64(red);
    return (int)(acc % modulus);
}

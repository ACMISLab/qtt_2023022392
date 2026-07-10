/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3120
 * Dataset record id: teacher::codenet_75b2cc16ce77ec7a_variant_a::grounded_direct_v1
 * sample_id: codenet_75b2cc16ce77ec7a_variant_a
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
int reduce_stride_modulated(const int *arr, int n, int stride, unsigned int pattern, int mod) {
    if (arr == 0 || n <= 0 || stride <= 0 || mod <= 1) {
        return 0;
    }

    long long acc = 0;
    int i = 0;
    while (i < n) {
        long long v = arr[i];
        if (v < 0) {
            v = -v;
        }

        long long base = (v + (i % mod)) % mod;
        long long weight = 1 % mod;
        unsigned int bits = pattern ^ (unsigned int)(i + 1);

        while (bits > 0) {
            if (bits & 1u) {
                weight = (weight * base) % mod;
            }
            base = (base * base + 1) % mod;
            bits >>= 1;
        }

        if (arr[i] >= 0) {
            acc += weight;
        } else {
            acc -= weight;
        }

        acc %= mod;
        if (acc < 0) {
            acc += mod;
        }

        i += stride;
    }

    return (int)acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_stride_modulated(const int *arr, int n, int stride, unsigned int pattern, int mod)
{
    if (arr == 0 || n <= 0 || stride <= 0 || mod <= 1) {
        return 0;
    }

    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    size_t vlmax = __riscv_vsetvlmax_e64m2();
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    int i = 0;
    while (i < n) {
        int remaining = (n - i + stride - 1) / stride;
        size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

        vint32m1_t vsrc = __riscv_vlse32_v_i32m1((const int32_t *)(arr + i), byte_stride, vl);
        vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vsrc, 0, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vidx_u = __riscv_vadd_vx_u32m1(__riscv_vmul_vx_u32m1(vid, (uint32_t)stride, vl), (uint32_t)i, vl);
        vint32m1_t vidx = __riscv_vreinterpret_v_u32m1_i32m1(vidx_u);

        vint32m1_t vidx_mod = __riscv_vrem_vx_i32m1(vidx, mod, vl);
        vint64m2_t vidx_mod64 = __riscv_vsext_vf2_i64m2(vidx_mod, vl);

        vint64m2_t v64 = __riscv_vsext_vf2_i64m2(vsrc, vl);
        vint64m2_t sign = __riscv_vsra_vx_i64m2(v64, 63, vl);
        vint64m2_t ax = __riscv_vxor_vv_i64m2(v64, sign, vl);
        vint64m2_t vabs = __riscv_vsub_vv_i64m2(ax, sign, vl);

        vint64m2_t vbase = __riscv_vrem_vx_i64m2(__riscv_vadd_vv_i64m2(vabs, vidx_mod64, vl), (long)mod, vl);
        vint64m2_t vweight = __riscv_vmv_v_x_i64m2((long long)(1 % mod), vl);

        vuint32m1_t vbits = __riscv_vxor_vx_u32m1(__riscv_vadd_vx_u32m1(vidx_u, 1u, vl), pattern, vl);
        while (1) {
            vbool32_t active = __riscv_vmsne_vx_u32m1_b32(vbits, 0u, vl);
            if (__riscv_vcpop_m_b32(active, vl) == 0) {
                break;
            }

            vbool32_t m_lsb =
                __riscv_vmand_mm_b32(active, __riscv_vmsne_vx_u32m1_b32(__riscv_vand_vx_u32m1(vbits, 1u, vl), 0u, vl), vl);

            vint64m2_t wprod = __riscv_vmul_vv_i64m2(vweight, vbase, vl);
            vint64m2_t wnext = __riscv_vrem_vx_i64m2(wprod, (long)mod, vl);
            vweight = __riscv_vmerge_vvm_i64m2(vweight, wnext, m_lsb, vl);

            vint64m2_t bsq = __riscv_vmul_vv_i64m2(vbase, vbase, vl);
            vint64m2_t bnext = __riscv_vrem_vx_i64m2(__riscv_vadd_vx_i64m2(bsq, 1, vl), (long)mod, vl);
            vbase = __riscv_vmerge_vvm_i64m2(vbase, bnext, active, vl);

            vbits = __riscv_vsrl_vx_u32m1(vbits, 1, vl);
        }

        vint64m2_t vnegw = __riscv_vneg_v_i64m2(vweight, vl);
        vint64m2_t vsigned = __riscv_vmerge_vvm_i64m2(vweight, vnegw, mneg, vl);
        vacc = __riscv_vadd_vv_i64m2(vacc, vsigned, vl);
        vacc = __riscv_vrem_vx_i64m2(vacc, (long)mod, vl);

        i += (int)vl * stride;
    }

    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vlmax);
    long long acc = 0;
    __riscv_vse64_v_i64m1((int64_t *)&acc, vred, 1);

    acc %= mod;
    if (acc < 0) {
        acc += mod;
    }
    return (int)acc;
}

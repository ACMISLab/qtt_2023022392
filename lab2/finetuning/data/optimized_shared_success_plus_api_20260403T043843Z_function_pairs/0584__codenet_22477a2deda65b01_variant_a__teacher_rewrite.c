/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0584
 * Dataset record id: teacher::codenet_22477a2deda65b01_variant_a::minimal_main_loop_v1
 * sample_id: codenet_22477a2deda65b01_variant_a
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
int transform_stride_suffix(const int *src, int *dst, int n, int stride, int mod) {
    if (src == 0 || dst == 0 || n <= 0 || stride <= 0 || mod <= 1) {
        return 0;
    }

    long long factor = 1 % mod;
    long long reduced = 0;

    for (int i = n - 1; i >= 0; --i) {
        int idx = i * stride;
        int v = src[idx] % mod;
        if (v < 0) {
            v += mod;
        }

        factor = (factor * (long long)(i + 1)) % mod;

        int updated;
        if (((v + i) & 1) != 0) {
            updated = (int)((v + factor) % mod);
        } else {
            updated = (int)((v + mod - factor) % mod);
        }

        dst[idx] = updated;
        reduced = (reduced + (long long)updated * (i + 1)) % mod;
    }

    return (int)reduced;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int transform_stride_suffix(const int *src, int *dst, int n, int stride, int mod)
{
    if (src == 0 || dst == 0 || n <= 0 || stride <= 0 || mod <= 1) {
        return 0;
    }

    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    const ptrdiff_t neg_byte_stride = -byte_stride;

    long long factor = 1 % mod;
    unsigned long long reduced = 0;

    int remaining = n;
    while (remaining > 0) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
        const int end = remaining - 1;

        const int *srcp = src + (ptrdiff_t)end * (ptrdiff_t)stride;
        int *dstp = dst + (ptrdiff_t)end * (ptrdiff_t)stride;

        vint32m1_t x = __riscv_vlse32_v_i32m1(srcp, neg_byte_stride, vl);

        vint32m1_t v = __riscv_vrem_vx_i32m1(x, mod, vl);
        vbool32_t vneg = __riscv_vmslt_vx_i32m1_b32(v, 0, vl);
        v = __riscv_vadd_vx_i32m1_m(vneg, v, mod, vl);

        vuint32m1_t lane = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vremain = __riscv_vmv_v_x_u32m1((unsigned int)remaining, vl);
        vuint32m1_t i_plus1_u = __riscv_vsub_vv_u32m1(vremain, lane, vl);
        vuint32m1_t i_u = __riscv_vsub_vx_u32m1(i_plus1_u, 1u, vl);

        int factor_buf[vl];
        for (size_t j = 0; j < vl; ++j) {
            factor = (factor * (long long)(remaining - (int)j)) % mod;
            factor_buf[j] = (int)factor;
        }
        vint32m1_t vf = __riscv_vle32_v_i32m1(factor_buf, vl);

        vuint32m1_t v_u = __riscv_vreinterpret_v_i32m1_u32m1(v);
        vuint32m1_t f_u = __riscv_vreinterpret_v_i32m1_u32m1(vf);

        vuint32m1_t parity_u = __riscv_vand_vx_u32m1(
            __riscv_vxor_vv_u32m1(v_u, i_u, vl), 1u, vl);
        vbool32_t odd = __riscv_vmsne_vx_u32m1_b32(parity_u, 0u, vl);

        vuint32m1_t sum_u = __riscv_vadd_vv_u32m1(v_u, f_u, vl);
        vbool32_t sum_ge = __riscv_vmsgeu_vx_u32m1_b32(sum_u, (unsigned int)mod, vl);
        sum_u = __riscv_vsub_vx_u32m1_m(sum_ge, sum_u, (unsigned int)mod, vl);
        vint32m1_t sum = __riscv_vreinterpret_v_u32m1_i32m1(sum_u);

        vint32m1_t diff = __riscv_vsub_vv_i32m1(v, vf, vl);
        vbool32_t v_lt_f = __riscv_vmsltu_vv_u32m1_b32(v_u, f_u, vl);
        diff = __riscv_vadd_vx_i32m1_m(v_lt_f, diff, mod, vl);

        vint32m1_t updated = diff;
        vint32m1_t delta = __riscv_vsub_vv_i32m1(sum, diff, vl);
        updated = __riscv_vadd_vv_i32m1_m(odd, updated, delta, vl);

        __riscv_vsse32_v_i32m1(dstp, neg_byte_stride, updated, vl);

        vint32m1_t i_plus1 = __riscv_vreinterpret_v_u32m1_i32m1(i_plus1_u);
        vint64m2_t prod = __riscv_vwmul_vv_i64m2(updated, i_plus1, vl);
        vint64m2_t term = __riscv_vrem_vx_i64m2(prod, (long long)mod, vl);

        vint64m1_t acc0 = __riscv_vmv_v_x_i64m1(0, vl);
        vint64m1_t partial = __riscv_vredsum_vs_i64m2_i64m1(term, acc0, vl);
        reduced += (unsigned long long)__riscv_vmv_x_s_i64m1_i64(partial);

        remaining -= (int)vl;
    }

    return (int)(reduced % (unsigned long long)mod);
}

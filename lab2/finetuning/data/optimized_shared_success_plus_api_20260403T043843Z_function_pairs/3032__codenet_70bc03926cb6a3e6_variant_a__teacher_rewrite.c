/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3032
 * Dataset record id: teacher::codenet_70bc03926cb6a3e6_variant_a::grounded_direct_v1
 * sample_id: codenet_70bc03926cb6a3e6_variant_a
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
int accumulate_stride_guarded(const int *input, int length, int stride, int mod, int *prefix_out) {
    if (input == 0 || prefix_out == 0 || length <= 0 || stride <= 0 || mod <= 1) {
        return 0;
    }

    long long acc = 1;
    int update_count = 0;
    const int *in_ptr = input;
    int *out_ptr = prefix_out;

    for (int i = 0; i < length; ++i) {
        int v = *in_ptr % mod;
        if (v < 0) {
            v += mod;
        }

        acc = (acc * (v + 1)) % mod;

        if (i > 0 && v < (mod >> 2)) {
            acc = (acc + out_ptr[-stride]) % mod;
            ++update_count;
        }

        *out_ptr = (int)acc;
        in_ptr += stride;
        out_ptr += stride;
    }

    return update_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_stride_guarded(const int *input, int length, int stride, int mod, int *prefix_out)
{
    if (input == 0 || prefix_out == 0 || length <= 0 || stride <= 0 || mod <= 1) {
        return 0;
    }

    const int threshold = mod >> 2;
    long long acc = 1;
    int update_count = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    const int *in_ptr = input;
    int *out_ptr = prefix_out;

    int v0 = (*in_ptr) % mod;
    if (v0 < 0) {
        v0 += mod;
    }
    acc = (acc * (long long)(v0 + 1)) % mod;
    *out_ptr = (int)acc;

    in_ptr += stride;
    out_ptr += stride;
    int remaining = length - 1;

    while (remaining > 0) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

        vint32m1_t vin =
            __riscv_vlse32_v_i32m1((const int32_t *)in_ptr, byte_stride, vl);

        vint32m1_t v = __riscv_vrem_vx_i32m1(vin, mod, vl);
        vbool32_t neg = __riscv_vmslt_vx_i32m1_b32(v, 0, vl);
        v = __riscv_vadd_vx_i32m1_m(neg, v, mod, vl);

        vbool32_t cond = __riscv_vmslt_vx_i32m1_b32(v, threshold, vl);
        update_count += (int)__riscv_vcpop_m_b32(cond, vl);

        vint32m1_t factors = __riscv_vadd_vx_i32m1(v, 1, vl);
        factors = __riscv_vadd_vx_i32m1_m(cond, factors, 1, vl);

        long long modll = (long long)mod;
        vint64m2_t pf = __riscv_vwadd_vx_i64m2(factors, 0, vl);
        vint64m2_t ones = __riscv_vmv_v_x_i64m2(1, vl);

        for (size_t s = 1; s < vl; s <<= 1) {
            vint64m2_t shifted = __riscv_vslideup_vx_i64m2(ones, pf, s, vl);
            vint64m2_t prod = __riscv_vmul_vv_i64m2(pf, shifted, vl);
            pf = __riscv_vrem_vx_i64m2(prod, modll, vl);
        }

        pf = __riscv_vmul_vx_i64m2(pf, acc, vl);
        pf = __riscv_vrem_vx_i64m2(pf, modll, vl);

        vint32m1_t vout = __riscv_vnsra_wx_i32m1(pf, 0, vl);
        __riscv_vsse32_v_i32m1((int32_t *)out_ptr, byte_stride, vout, vl);

        acc = (long long)out_ptr[(ptrdiff_t)(vl - 1) * (ptrdiff_t)stride];
        in_ptr += (ptrdiff_t)vl * (ptrdiff_t)stride;
        out_ptr += (ptrdiff_t)vl * (ptrdiff_t)stride;
        remaining -= (int)vl;
    }

    return update_count;
}

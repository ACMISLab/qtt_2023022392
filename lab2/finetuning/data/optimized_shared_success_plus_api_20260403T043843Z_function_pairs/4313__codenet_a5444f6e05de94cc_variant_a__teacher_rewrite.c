/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4313
 * Dataset record id: teacher::codenet_a5444f6e05de94cc_variant_a::grounded_direct_v1
 * sample_id: codenet_a5444f6e05de94cc_variant_a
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
int masked_stride_fold(const int *data, int n, unsigned int pattern, int mod)
{
    if (data == 0 || n <= 0 || mod <= 1) {
        return 0;
    }

    long long acc = 0;
    long long scale = 1 % mod;
    unsigned int stride = 1U;

    while (pattern) {
        if (pattern & 1U) {
            int idx = (int)(stride - 1U);
            while (idx < n) {
                long long v = *(data + idx);
                if (v < 0) {
                    v = -v;
                }

                if ((idx / (int)stride) & 1) {
                    acc = (acc + v * scale) % mod;
                } else {
                    acc = (acc - v * scale) % mod;
                }

                idx += (int)stride;
            }
        }

        pattern >>= 1U;
        scale = (scale * scale + (long long)stride) % mod;

        if (stride < (unsigned int)n) {
            if (stride > ((unsigned int)n >> 1U)) {
                stride = (unsigned int)n;
            } else {
                stride <<= 1U;
            }
        }
    }

    if (acc < 0) {
        acc += mod;
    }
    return (int)acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int masked_stride_fold(const int *data, int n, unsigned int pattern, int mod)
{
    if (data == 0 || n <= 0 || mod <= 1) {
        return 0;
    }

    long long acc = 0;
    long long scale = 1 % mod;
    unsigned int stride = 1U;

    while (pattern) {
        if (pattern & 1U) {
            const int s = (int)stride;
            const int idx0 = s - 1;

            if (idx0 < n) {
                const size_t count = (size_t)(((n - 1 - idx0) / s) + 1);
                const ptrdiff_t byte_stride = (ptrdiff_t)s * (ptrdiff_t)sizeof(int);

                size_t vlmax = __riscv_vsetvl_e32m1(count);
                vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

                size_t processed = 0;
                while (processed < count) {
                    const size_t vl = __riscv_vsetvl_e32m1(count - processed);
                    const int *base = data + idx0 + (ptrdiff_t)(processed * (size_t)s);

                    const vint32m1_t v32 = __riscv_vlse32_v_i32m1((const int32_t *)base, byte_stride, vl);
                    const vint64m2_t v64 = __riscv_vwmul_vx_i64m2(v32, 1, vl);

                    const vint64m2_t sgn = __riscv_vsra_vx_i64m2(v64, 63, vl);
                    const vint64m2_t x1 = __riscv_vxor_vv_i64m2(v64, sgn, vl);
                    const vint64m2_t vabs = __riscv_vsub_vv_i64m2(x1, sgn, vl);

                    const vint64m2_t prod = __riscv_vmul_vx_i64m2(vabs, scale, vl);

                    const vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                    const vuint32m1_t idp = __riscv_vadd_vx_u32m1(vid, (uint32_t)processed, vl);
                    const vuint32m1_t parity = __riscv_vand_vx_u32m1(idp, 1u, vl);
                    const vbool32_t m_odd = __riscv_vmsne_vx_u32m1_b32(parity, 0u, vl);
                    const vint64m2_t neg_prod = __riscv_vneg_v_i64m2(prod, vl);
                    const vint64m2_t signed_prod = __riscv_vmerge_vvm_i64m2(neg_prod, prod, m_odd, vl);
                    const vint64m2_t term = __riscv_vrem_vx_i64m2(signed_prod, (long long)mod, vl);

                    vacc = __riscv_vadd_vv_i64m2(vacc, term, vl);
                    vacc = __riscv_vrem_vx_i64m2(vacc, (long long)mod, vl);

                    processed += vl;
                }

                const size_t vl1 = __riscv_vsetvl_e64m1(1);
                const vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vl1);
                const vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vlmax);

                long long sum_terms = 0;
                __riscv_vse64_v_i64m1((int64_t *)&sum_terms, vred, vl1);

                acc = (acc + sum_terms) % mod;
            }
        }

        pattern >>= 1U;
        scale = (scale * scale + (long long)stride) % mod;

        if (stride < (unsigned int)n) {
            if (stride > ((unsigned int)n >> 1U)) {
                stride = (unsigned int)n;
            } else {
                stride <<= 1U;
            }
        }
    }

    if (acc < 0) {
        acc += mod;
    }
    return (int)acc;
}

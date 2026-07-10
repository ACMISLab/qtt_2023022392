/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5169
 * Dataset record id: teacher::codenet_cc93ba410defa503_variant_a::grounded_direct_v1
 * sample_id: codenet_cc93ba410defa503_variant_a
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
long long sieve_guided_stride_reduce(const int *input, int n, int stride, int maxn, int threshold, int *spf, int *prime_buf, int *marks) {
    int i, j;
    int prime_count = 0;
    long long acc = 0;

    if (!input || !spf || !prime_buf || !marks || n <= 0 || stride <= 0 || maxn < 2) {
        return 0;
    }

    for (i = 0; i < maxn; ++i) {
        spf[i] = 0;
    }
    spf[1] = 1;

    for (i = 0; i < n; ++i) {
        marks[i] = 0;
    }

    for (i = 2; i < maxn; ++i) {
        if (spf[i] == 0) {
            spf[i] = i;
            prime_buf[prime_count++] = i;
        }
        for (j = 0; j < prime_count; ++j) {
            int p = prime_buf[j];
            long long composite = (long long)i * (long long)p;
            if (composite >= maxn || p > spf[i]) {
                break;
            }
            spf[(int)composite] = p;
        }
    }

    for (i = 0; i < n; i += stride) {
        int v = *(input + i);
        int idx = v >= 0 ? v : -v;
        if (idx >= maxn) {
            idx %= maxn;
        }

        if (idx < 2) {
            acc += v;
            continue;
        }

        if (spf[idx] <= threshold) {
            acc += (long long)v - spf[idx];
            *(marks + i) = 1;
        } else {
            acc += (long long)v + spf[idx];
            if (i + stride < n) {
                *(marks + i + stride) += 1;
            }
        }
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long sieve_guided_stride_reduce(const int *input, int n, int stride, int maxn, int threshold, int *spf, int *prime_buf, int *marks)
{
    int i, j;
    int prime_count = 0;
    long long acc = 0;

    if (!input || !spf || !prime_buf || !marks || n <= 0 || stride <= 0 || maxn < 2) {
        return 0;
    }

    for (i = 0; i < maxn; ++i) {
        spf[i] = 0;
    }
    spf[1] = 1;

    for (i = 0; i < n; ++i) {
        marks[i] = 0;
    }

    for (i = 2; i < maxn; ++i) {
        if (spf[i] == 0) {
            spf[i] = i;
            prime_buf[prime_count++] = i;
        }
        for (j = 0; j < prime_count; ++j) {
            int p = prime_buf[j];
            long long composite = (long long)i * (long long)p;
            if (composite >= maxn || p > spf[i]) {
                break;
            }
            spf[(int)composite] = p;
        }
    }

    int steps = (n + stride - 1) / stride;
    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint64m2_t vacc = __riscv_vwadd_vx_i64m2(vzero32, 0, vlmax);

    int step = 0;
    while (step < steps) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(steps - step));
        ptrdiff_t base = (ptrdiff_t)step * (ptrdiff_t)stride;

        const int32_t *in_ptr = (const int32_t *)(input + base);
        vint32m1_t vin = __riscv_vlse32_v_i32m1(in_ptr, byte_stride, vl);
        vuint32m1_t vu = __riscv_vlse32_v_u32m1((const uint32_t *)in_ptr, byte_stride, vl);

        vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vin, 0, vl);
        vuint32m1_t vneg_u = __riscv_vsub_vv_u32m1(__riscv_vmv_v_x_u32m1(0, vl), vu, vl);
        vuint32m1_t vabs_u = __riscv_vmerge_vvm_u32m1(vu, vneg_u, mneg, vl);

        vuint32m1_t vidx = __riscv_vremu_vx_u32m1(vabs_u, (unsigned int)maxn, vl);
        vuint32m1_t vidx_bytes = __riscv_vsll_vx_u32m1(vidx, 2, vl);
        vint32m1_t vspf = __riscv_vluxei32_v_i32m1((const int32_t *)spf, vidx_bytes, vl);

        vbool32_t midx_lt2 = __riscv_vmsltu_vx_u32m1_b32(vidx, 2u, vl);
        vbool32_t midx_ge2 = __riscv_vmnot_m_b32(midx_lt2, vl);
        vbool32_t msmall = __riscv_vmsle_vx_i32m1_b32(vspf, threshold, vl);

        vbool32_t mminus = __riscv_vmand_mm_b32(midx_ge2, msmall, vl);
        vbool32_t melse = __riscv_vmand_mm_b32(midx_ge2, __riscv_vmnot_m_b32(msmall, vl), vl);

        vint64m2_t vv64 = __riscv_vwadd_vx_i64m2(vin, 0, vl);
        vint64m2_t vplus64 = __riscv_vwadd_wv_i64m2(vv64, vspf, vl);
        vint64m2_t vminus64 = __riscv_vwsub_wv_i64m2(vv64, vspf, vl);

        vint64m2_t vge2 = __riscv_vmerge_vvm_i64m2(vplus64, vminus64, mminus, vl);
        vint64m2_t vcontrib = __riscv_vmerge_vvm_i64m2(vv64, vge2, midx_ge2, vl);
        vacc = __riscv_vadd_vv_i64m2(vacc, vcontrib, vl);

        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vsse32_v_i32m1_m(mminus, (int32_t *)(marks + base), byte_stride, vone, vl);

        if (steps > 1 && base + stride < n) {
            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t vstep = __riscv_vadd_vx_u32m1(vid, (uint32_t)step, vl);
            vbool32_t mhas_next =
                __riscv_vmsltu_vx_u32m1_b32(vstep, (uint32_t)(steps - 1), vl);
            vbool32_t mnext = __riscv_vmand_mm_b32(melse, mhas_next, vl);
            __riscv_vsse32_v_i32m1_m(mnext, (int32_t *)(marks + base + stride), byte_stride, vone, vl);
        }

        step += (int)vl;
    }

    size_t vl_red = __riscv_vsetvl_e64m2(vlmax);
    vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, vl_red);
    vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero64, vl_red);
    int64_t acc64 = 0;
    __riscv_vse64_v_i64m1(&acc64, vsum, 1);
    acc = (long long)acc64;

    return acc;
}

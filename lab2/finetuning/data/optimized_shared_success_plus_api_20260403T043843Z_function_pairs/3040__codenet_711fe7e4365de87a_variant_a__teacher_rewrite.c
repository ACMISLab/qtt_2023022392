/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3040
 * Dataset record id: teacher::codenet_711fe7e4365de87a_variant_a::grounded_direct_v1
 * sample_id: codenet_711fe7e4365de87a_variant_a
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
long long strided_modexp_reduce(const int *values, int length, int stride, unsigned int base_exp, int mod, int threshold, int *marks) {
    if (!values || length <= 0 || stride <= 0 || mod <= 1) {
        return 0;
    }

    long long total = 0;
    int i = 0;
    while (i < length) {
        int idx = i * stride;
        long long x = values[idx] % mod;
        if (x < 0) {
            x += mod;
        }

        unsigned int e = base_exp + (unsigned int)(i & 7);
        long long powv = 1 % mod;
        while (e > 0) {
            if (e & 1U) {
                powv = (powv * x) % mod;
            }
            x = (x * x) % mod;
            e >>= 1;
        }

        if (powv >= threshold) {
            total += powv;
            if (marks) {
                marks[i] = 1;
            }
        } else {
            total -= (long long)(threshold - (int)powv);
            if (marks) {
                marks[i] = 0;
            }
        }

        i++;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long strided_modexp_reduce(const int *values, int length, int stride, unsigned int base_exp, int mod, int threshold, int *marks)
{
    if (!values || length <= 0 || stride <= 0 || mod <= 1) {
        return 0;
    }

    const long long modll = (long long)mod;
    const long long thr = (long long)threshold;
    const long long one = 1LL % modll;

    size_t vlmax = __riscv_vsetvl_e64m2((size_t)-1);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    int i = 0;
    while (i < length) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(length - i));

        vuint32m1_t vlane = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vi = __riscv_vadd_vx_u32m1(vlane, (unsigned)i, vl);
        vuint32m1_t vidx = __riscv_vmul_vx_u32m1(vi, (unsigned)stride, vl);
        vidx = __riscv_vmul_vx_u32m1(vidx, 4u, vl);

        vint32m1_t vvals = __riscv_vloxei32_v_i32m1((const int32_t *)values, vidx, vl);
        vint64m2_t vx = __riscv_vwadd_vx_i64m2(vvals, 0, vl);
        vx = __riscv_vrem_vx_i64m2(vx, modll, vl);
        vbool32_t mneg = __riscv_vmslt_vx_i64m2_b32(vx, 0, vl);
        vx = __riscv_vadd_vx_i64m2_m(mneg, vx, modll, vl);

        vuint32m1_t vexp_low = __riscv_vand_vx_u32m1(vi, 7u, vl);
        vuint32m1_t ve = __riscv_vadd_vx_u32m1(vexp_low, (unsigned)base_exp, vl);

        vint64m2_t vpow = __riscv_vmv_v_x_i64m2(one, vl);

        for (int bit = 0; bit < 32; ++bit) {
            vuint32m1_t vodd = __riscv_vand_vx_u32m1(ve, 1u, vl);
            vbool32_t modd = __riscv_vmsne_vx_u32m1_b32(vodd, 0u, vl);

            vpow = __riscv_vmul_vv_i64m2_m(modd, vpow, vx, vl);
            vpow = __riscv_vrem_vx_i64m2_m(modd, vpow, modll, vl);

            vx = __riscv_vmul_vv_i64m2(vx, vx, vl);
            vx = __riscv_vrem_vx_i64m2(vx, modll, vl);

            ve = __riscv_vsrl_vx_u32m1(ve, 1u, vl);
        }

        vbool32_t mge = __riscv_vmsge_vx_i64m2_b32(vpow, thr, vl);
        if (marks) {
            vint32m1_t vmark = __riscv_vmv_v_x_i32m1(0, vl);
            vmark = __riscv_vadd_vx_i32m1_m(mge, vmark, 1, vl);
            __riscv_vse32_v_i32m1((int32_t *)&marks[i], vmark, vl);
        }

        vbool32_t mlt = __riscv_vmslt_vx_i64m2_b32(vpow, thr, vl);
        vint64m2_t vdelta = vpow;
        vdelta = __riscv_vsub_vx_i64m2_m(mlt, vdelta, thr, vl);
        vacc = __riscv_vadd_vv_i64m2(vacc, vdelta, vl);

        i += (int)vl;
    }

    long long total = 0;
    long long lanes[vlmax];
    __riscv_vse64_v_i64m2((int64_t *)lanes, vacc, vlmax);
    for (size_t j = 0; j < vlmax; ++j) {
        total += lanes[j];
    }
    return total;
}

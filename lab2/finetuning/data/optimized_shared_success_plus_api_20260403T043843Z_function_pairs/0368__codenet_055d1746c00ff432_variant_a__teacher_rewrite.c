/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0368
 * Dataset record id: teacher::codenet_055d1746c00ff432_variant_a::grounded_direct_v1
 * sample_id: codenet_055d1746c00ff432_variant_a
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
unsigned long long stride_conditional_reduce(const int *src, int *dst, unsigned char *alive, int n, int stride, int max_delta)
{
    int i;
    int lane;
    int step = (stride > 0) ? stride : 1;
    long long limit = (max_delta >= 0) ? (long long)max_delta : 0LL;
    unsigned long long acc = 0ULL;

    for (i = 0; i < n; ++i) {
        dst[i] = src[i];
        alive[i] = 1u;
    }

    for (lane = 0; lane < step && lane < n; ++lane) {
        int baseline = dst[lane];
        int idx;
        for (idx = lane + step; idx < n; idx += step) {
            int current = dst[idx];
            long long delta = (long long)current - (long long)baseline;
            if (delta < 0) {
                delta = -delta;
            }

            if (delta > limit) {
                alive[idx] = 0u;
                dst[idx] = baseline;
            } else {
                long long blended = (long long)baseline + (((long long)current - (long long)baseline) / 2LL);
                baseline = (int)blended;
                dst[idx] = baseline;
            }
        }
    }

    for (i = 0; i < n; ++i) {
        long long v = (long long)dst[i];
        if (v < 0) {
            v = -v;
        }

        if (alive[i]) {
            acc += (unsigned long long)v;
        } else {
            acc += (unsigned long long)((i % step) + 1);
        }
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
unsigned long long stride_conditional_reduce(const int *src, int *dst, unsigned char *alive, int n, int stride, int max_delta)
{
    int i;
    int lane;
    int step = (stride > 0) ? stride : 1;
    long long limit = (max_delta >= 0) ? (long long)max_delta : 0LL;
    unsigned long long acc = 0ULL;

    i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vsrc = __riscv_vle32_v_i32m1(src + i, vl);
        __riscv_vse32_v_i32m1(dst + i, vsrc, vl);
        vuint8m1_t vone = __riscv_vmv_v_x_u8m1(1u, vl);
        __riscv_vse8_v_u8m1(alive + i, vone, vl);
        i += (int)vl;
    }

    for (lane = 0; lane < step && lane < n; ++lane) {
        int baseline = dst[lane];
        int idx;
        for (idx = lane + step; idx < n; idx += step) {
            int current = dst[idx];
            long long delta = (long long)current - (long long)baseline;
            if (delta < 0) {
                delta = -delta;
            }

            if (delta > limit) {
                alive[idx] = 0u;
                dst[idx] = baseline;
            } else {
                long long blended = (long long)baseline + (((long long)current - (long long)baseline) / 2LL);
                baseline = (int)blended;
                dst[idx] = baseline;
            }
        }
    }

    if (n > 0) {
        size_t vlmax = __riscv_vsetvlmax_e64m2();
        vuint64m2_t vacc = __riscv_vmv_v_x_u64m2(0ULL, vlmax);

        i = 0;
        while (i < n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

            vint32m1_t vdst32 = __riscv_vle32_v_i32m1(dst + i, vl);
            vint64m2_t vdst64 = __riscv_vwadd_vx_i64m2(vdst32, 0, vl);
            vbool32_t mneg = __riscv_vmslt_vx_i64m2_b32(vdst64, 0, vl);
            vint64m2_t vneg = __riscv_vneg_v_i64m2(vdst64, vl);
            vint64m2_t vabs_s = __riscv_vmerge_vvm_i64m2(vdst64, vneg, mneg, vl);
            vuint64m2_t vabs = __riscv_vreinterpret_v_i64m2_u64m2(vabs_s);

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t vidx = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
            vuint32m1_t vmod = __riscv_vremu_vx_u32m1(vidx, (uint32_t)step, vl);
            vuint32m1_t vmod1 = __riscv_vadd_vx_u32m1(vmod, 1u, vl);
            vuint64m2_t vmod1_64 = __riscv_vwaddu_vx_u64m2(vmod1, 0u, vl);

            vuint8mf4_t val8 = __riscv_vle8_v_u8mf4(alive + i, vl);
            vuint16mf2_t val16 = __riscv_vwaddu_vx_u16mf2(val8, 0u, vl);
            vuint32m1_t val32 = __riscv_vwaddu_vx_u32m1(val16, 0u, vl);
            vuint64m2_t val64 = __riscv_vwaddu_vx_u64m2(val32, 0u, vl);

            vuint64m2_t vdiff = __riscv_vsub_vv_u64m2(vabs, vmod1_64, vl);
            vuint64m2_t vprod = __riscv_vmul_vv_u64m2(vdiff, val64, vl);
            vuint64m2_t vcontrib = __riscv_vadd_vv_u64m2(vmod1_64, vprod, vl);
            vacc = __riscv_vadd_vv_u64m2(vacc, vcontrib, vl);

            i += (int)vl;
        }

        vuint64m1_t vzero = __riscv_vmv_v_x_u64m1(0ULL, 1);
        vuint64m1_t vred = __riscv_vredsum_vs_u64m2_u64m1(vacc, vzero, vlmax);
        uint64_t tmp;
        __riscv_vse64_v_u64m1(&tmp, vred, 1);
        acc = (unsigned long long)tmp;
    }

    return acc;
}

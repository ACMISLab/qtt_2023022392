/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5049
 * Dataset record id: teacher::codenet_c5ab453698f129ed_variant_a::grounded_direct_v1
 * sample_id: codenet_c5ab453698f129ed_variant_a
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
long long smooth_clip_strided(const int *src, int *dst, unsigned long n, unsigned long stride, int max_step) {
    unsigned long i = 0;
    long long sum = 0;

    if (n == 0) return 0;
    if (stride == 0) stride = 1;
    if (max_step < 0) max_step = -max_step;

    while (i < n) {
        int raw = src[i * stride];
        int prev = (i == 0) ? raw : dst[i - 1];
        int low = prev - max_step;
        int high = prev + max_step;
        int v = raw;

        if (v < low) {
            v = low;
        } else if (v > high) {
            v = high;
        }

        dst[i] = v;
        sum += (long long)v;
        i++;
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long smooth_clip_strided(const int *src, int *dst, unsigned long n, unsigned long stride, int max_step)
{
    if (n == 0) return 0;
    if (stride == 0) stride = 1;
    if (max_step < 0) max_step = -max_step;

    unsigned long i = 0;
    int prev = src[0];
    dst[0] = prev;
    long long sum0 = (long long)prev;
    i = 1;
    if (i >= n) return sum0;

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    const size_t kCap = 8;
    size_t vl = __riscv_vsetvl_e32m1(kCap);
    vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vl);

    unsigned long vec_end = n - ((n - i) % (unsigned long)vl);

    while (i < vec_end) {
        const int32_t *base = (const int32_t *)(src + i * stride);
        vint32m1_t vraw = __riscv_vlse32_v_i32m1(base, byte_stride, vl);
        vint32m1_t vout = vraw;

        for (size_t iter = 0; iter < vl; ++iter) {
            vint32m1_t vprev = __riscv_vslide1up_vx_i32m1(vout, prev, vl);
            vint32m1_t vlow = __riscv_vsub_vx_i32m1(vprev, max_step, vl);
            vint32m1_t vhigh = __riscv_vadd_vx_i32m1(vprev, max_step, vl);
            vout = __riscv_vmax_vv_i32m1(vraw, vlow, vl);
            vout = __riscv_vmin_vv_i32m1(vout, vhigh, vl);
        }

        __riscv_vse32_v_i32m1((int32_t *)(dst + i), vout, vl);

        vint64m2_t vout64 = __riscv_vsext_vf2_i64m2(vout, vl);
        vsum = __riscv_vadd_vv_i64m2(vsum, vout64, vl);

        vint32m1_t vlast = __riscv_vslidedown_vx_i32m1(vout, vl - 1, vl);
        prev = __riscv_vmv_x_s_i32m1_i32(vlast);
        i += (unsigned long)vl;
    }

    while (i < n) {
        int raw = src[i * stride];
        int low = prev - max_step;
        int high = prev + max_step;
        int v = raw;

        if (v < low) {
            v = low;
        } else if (v > high) {
            v = high;
        }

        dst[i] = v;
        sum0 += (long long)v;
        prev = v;
        i++;
    }

    vint64m1_t vinit = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vres = __riscv_vredsum_vs_i64m2_i64m1(vsum, vinit, vl);
    long long vs = __riscv_vmv_x_s_i64m1_i64(vres);

    return sum0 + vs;
}

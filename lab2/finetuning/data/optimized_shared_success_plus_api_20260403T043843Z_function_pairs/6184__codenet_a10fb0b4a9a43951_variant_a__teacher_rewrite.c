/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6184
 * Dataset record id: teacher::codenet_a10fb0b4a9a43951_variant_a::whitelist_strict_v1
 * sample_id: codenet_a10fb0b4a9a43951_variant_a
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
int gcd_stride_conditional_reduce(const int *src, int n, int stride, int threshold, int *dst) {
    if (src == 0 || dst == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int idx = 0;
    int out_idx = 0;
    int reduced_sum = 0;

    while (idx + stride < n) {
        int x = src[idx];
        int y = src[idx + stride];

        if (x < 0) x = -x;
        if (y < 0) y = -y;

        if (x == 0 || y == 0) {
            int g = (x == 0) ? y : x;
            dst[out_idx] = (g >= threshold) ? g : 0;
            if (g >= threshold) {
                reduced_sum += g;
            }
            out_idx++;
            idx += 2 * stride;
            continue;
        }

        while (x != y) {
            if (x > y) {
                x -= y;
            } else {
                y -= x;
            }
        }

        if (x >= threshold) {
            dst[out_idx] = x;
            reduced_sum += x;
        } else {
            dst[out_idx] = 0;
        }

        out_idx++;
        idx += 2 * stride;
    }

    if (idx < n) {
        int tail = src[idx];
        if (tail < 0) {
            tail = -tail;
        }
        dst[out_idx] = (tail >= threshold) ? tail : 0;
        if (tail >= threshold) {
            reduced_sum += tail;
        }
    }

    return reduced_sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int gcd_stride_conditional_reduce(const int *src, int n, int stride, int threshold, int *dst)
{
    if (src == 0 || dst == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int count = 0;
    for (int t = 0; t + stride < n; t += 2 * stride) {
        count++;
    }

    long long reduced_sum = 0;
    if (count > 0) {
        const ptrdiff_t byte_stride = (ptrdiff_t)2 * (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

        const size_t vlmax = __riscv_vsetvl_e64m2((size_t)count);
        vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vlmax);

        int i = 0;
        while (i < count) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));

            const size_t x_off = (size_t)2 * (size_t)i * (size_t)stride;
            const size_t y_off = x_off + (size_t)stride;
            const int32_t *x_base = (const int32_t *)(src + x_off);
            const int32_t *y_base = (const int32_t *)(src + y_off);

            vint32m1_t vx = __riscv_vlse32_v_i32m1(x_base, byte_stride, vl);
            vint32m1_t vy = __riscv_vlse32_v_i32m1(y_base, byte_stride, vl);

            vbool32_t x_neg = __riscv_vmslt_vx_i32m1_b32(vx, 0, vl);
            vbool32_t y_neg = __riscv_vmslt_vx_i32m1_b32(vy, 0, vl);
            vint32m1_t ax = __riscv_vmerge_vvm_i32m1(vx, __riscv_vneg_v_i32m1(vx, vl), x_neg, vl);
            vint32m1_t by = __riscv_vmerge_vvm_i32m1(vy, __riscv_vneg_v_i32m1(vy, vl), y_neg, vl);

            vint32m1_t a = ax;
            vint32m1_t b = by;
            vbool32_t active = __riscv_vmsne_vx_i32m1_b32(b, 0, vl);
            while (__riscv_vcpop_m_b32(active, vl) != 0) {
                vint32m1_t rem = __riscv_vrem_vv_i32m1_m(active, a, b, vl);
                a = __riscv_vmerge_vvm_i32m1(a, b, active, vl);
                b = __riscv_vmerge_vvm_i32m1(b, rem, active, vl);
                active = __riscv_vmsne_vx_i32m1_b32(b, 0, vl);
            }

            vbool32_t keep = __riscv_vmsge_vx_i32m1_b32(a, threshold, vl);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t out = __riscv_vmerge_vvm_i32m1(vzero, a, keep, vl);

            __riscv_vse32_v_i32m1((int32_t *)(dst + i), out, vl);

            vint64m2_t out64 = __riscv_vwadd_vx_i64m2(out, 0, vl);
            vsum = __riscv_vadd_vv_i64m2(vsum, out64, vl);

            i += (int)vl;
        }

        size_t vl1 = __riscv_vsetvl_e64m1(1);
        vint64m1_t vzero1 = __riscv_vmv_v_x_i64m1(0, vl1);
        vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vsum, vzero1, vlmax);
        __riscv_vse64_v_i64m1((int64_t *)&reduced_sum, vred, vl1);
    }

    const long long idx = (long long)count * 2LL * (long long)stride;
    if (idx < (long long)n) {
        int tail = src[idx];
        if (tail < 0) {
            tail = -tail;
        }
        if (tail >= threshold) {
            dst[count] = tail;
            reduced_sum += (long long)tail;
        } else {
            dst[count] = 0;
        }
    }

    return (int)reduced_sum;
}

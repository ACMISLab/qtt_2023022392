/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1930
 * Dataset record id: teacher::codenet_4542b671ed43469b_variant_a::grounded_direct_v1
 * sample_id: codenet_4542b671ed43469b_variant_a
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
long long count_split_quadruples_stride(
    const int *values,
    int length,
    int stride,
    int target,
    int bias,
    int *pair_hist,
    int hist_len
) {
    if (values == 0 || pair_hist == 0 || length < 4 || stride <= 0 || hist_len <= 0) {
        return 0;
    }

    for (int i = 0; i < hist_len; ++i) {
        pair_hist[i] = 0;
    }

    int mid = length / 2;
    if (mid < 2 || (length - mid) < 2) {
        return 0;
    }

    for (int a = 0; a < mid; a += stride) {
        int va = values[a];
        for (int b = a + stride; b < mid; b += stride) {
            int idx = va + values[b] + bias;
            if ((unsigned int)idx < (unsigned int)hist_len) {
                pair_hist[idx] += 1;
            }
        }
    }

    long long ans = 0;
    for (int c = mid; c < length; c += stride) {
        int vc = values[c];
        for (int d = c + stride; d < length; d += stride) {
            int need = target - (vc + values[d]) + bias;
            if ((unsigned int)need < (unsigned int)hist_len) {
                ans += (long long)pair_hist[need];
            }
        }
    }

    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long count_split_quadruples_stride(const int *values, int length, int stride, int target, int bias, int *pair_hist, int hist_len)
{
    if (values == 0 || pair_hist == 0 || length < 4 || stride <= 0 || hist_len <= 0) {
        return 0;
    }

    for (int i = 0; i < hist_len;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(hist_len - i));
        __riscv_vse32_v_i32m1((int32_t *)(pair_hist + i), __riscv_vmv_v_x_i32m1(0, vl), vl);
        i += (int)vl;
    }

    int mid = length / 2;
    if (mid < 2 || (length - mid) < 2) {
        return 0;
    }

    for (int a = 0; a < mid; a += stride) {
        int va = values[a];
        for (int b = a + stride; b < mid; b += stride) {
            int idx = va + values[b] + bias;
            if ((unsigned int)idx < (unsigned int)hist_len) {
                pair_hist[idx] += 1;
            }
        }
    }

    long long ans = 0;
    int target_bias = target + bias;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);

    for (int c = mid; c < length; c += stride) {
        int d0 = c + stride;
        if (d0 >= length) {
            continue;
        }

        int vc = values[c];
        int total = (length - d0 + stride - 1) / stride;

        size_t vlacc = __riscv_vsetvl_e32m1((size_t)total);
        vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlacc);

        int d = d0;
        while (d < length) {
            int rem = (length - d + stride - 1) / stride;
            size_t vl = __riscv_vsetvl_e32m1((size_t)rem);

            vint32m1_t vd = __riscv_vlse32_v_i32m1((const int32_t *)(values + d), byte_stride, vl);
            vint32m1_t vsum = __riscv_vadd_vx_i32m1(vd, vc, vl);
            vint32m1_t vneed = __riscv_vsub_vv_i32m1(__riscv_vmv_v_x_i32m1(target_bias, vl), vsum, vl);

            vbool32_t mge0 = __riscv_vmsge_vx_i32m1_b32(vneed, 0, vl);
            vbool32_t mlt = __riscv_vmslt_vx_i32m1_b32(vneed, hist_len, vl);
            vbool32_t mvalid = __riscv_vmand_mm_b32(mge0, mlt, vl);

            vint32m1_t vneed_safe = __riscv_vmerge_vxm_i32m1(vneed, 0, mvalid, vl);
            vuint32m1_t vind = __riscv_vreinterpret_v_i32m1_u32m1(vneed_safe);

            vint32m1_t vhist = __riscv_vluxei32_v_i32m1((const int32_t *)pair_hist, vind, vl);
            vhist = __riscv_vmerge_vxm_i32m1(vhist, 0, mvalid, vl);

            vint64m2_t vhist64 = __riscv_vwadd_vx_i64m2(vhist, 0, vl);
            vacc = __riscv_vadd_vv_i64m2(vacc, vhist64, vl);

            d += stride * (int)vl;
        }

        vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vacc, __riscv_vmv_v_x_i64m1(0, 1), vlacc);
        int64_t partial;
        __riscv_vse64_v_i64m1(&partial, vsum, 1);
        ans += (long long)partial;
    }

    return ans;
}

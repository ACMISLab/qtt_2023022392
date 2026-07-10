/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1769
 * Dataset record id: teacher::codenet_3f2ac5338bb2a79b_variant_a::grounded_direct_v1
 * sample_id: codenet_3f2ac5338bb2a79b_variant_a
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
int stride_reduce_update(const int *src, int n, int max_stride, int threshold, int *out) {
    if (src == 0 || out == 0 || n <= 0) {
        return 0;
    }

    if (max_stride < 1) {
        max_stride = 1;
    }
    if (max_stride > n) {
        max_stride = n;
    }

    for (int i = 0; i < n; ++i) {
        out[i] = 0;
    }

    int updates = 0;

    for (int stride = 1; stride <= max_stride; ++stride) {
        long long sum = 0;
        int count = 0;

        const int *p = src + (stride - 1);
        for (int j = stride - 1; j < n; j += stride, p += stride) {
            sum += (long long)(*p);
            ++count;
        }

        if (count == 0) {
            continue;
        }

        int avg = (int)(sum / count);

        p = src + (stride - 1);
        int *q = out + (stride - 1);
        for (int j = stride - 1; j < n; j += stride, p += stride, q += stride) {
            int diff = *p - avg;
            if (diff > threshold) {
                *q += diff;
                ++updates;
            } else if (diff < -threshold) {
                *q -= (-diff + 1) / 2;
                ++updates;
            }
        }
    }

    return updates;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_reduce_update(const int *src, int n, int max_stride, int threshold, int *out)
{
    if (src == 0 || out == 0 || n <= 0) {
        return 0;
    }

    if (max_stride < 1) {
        max_stride = 1;
    }
    if (max_stride > n) {
        max_stride = n;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(out + i, vz, vl);
        i += (int)vl;
    }

    int updates = 0;
    int neg_threshold = -threshold;

    for (int stride = 1; stride <= max_stride; ++stride) {
        int start = stride - 1;
        int count = ((n - 1) - start) / stride + 1;
        if (count <= 0) {
            continue;
        }

        ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
        vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vlmax);

        int i = 0;
        while (i < count) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
            const int *base = src + start + i * stride;
            vint32m1_t v = __riscv_vlse32_v_i32m1(base, byte_stride, vl);
            vint64m2_t v64 = __riscv_vwcvt_x_x_v_i64m2(v, vl);
            vsum = __riscv_vadd_vv_i64m2_tu(vsum, vsum, v64, vl);
            i += (int)vl;
        }

        vint64m1_t vsum_red = __riscv_vredsum_vs_i64m2_i64m1(vsum, __riscv_vmv_v_x_i64m1(0, 1), vlmax);
        int64_t sum = 0;
        __riscv_vse64_v_i64m1(&sum, vsum_red, 1);

        int avg = (int)((long long)sum / (long long)count);

        if (threshold < 0) {
            const int *p = src + start;
            int *q = out + start;
            for (int j = start; j < n; j += stride, p += stride, q += stride) {
                int diff = *p - avg;
                if (diff > threshold) {
                    *q += diff;
                    ++updates;
                } else if (diff < -threshold) {
                    *q -= (-diff + 1) / 2;
                    ++updates;
                }
            }
        } else {
            vint32m1_t vupd = __riscv_vmv_v_x_i32m1(0, vlmax);
            i = 0;
            while (i < count) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
                const int *sp = src + start + i * stride;
                int *op = out + start + i * stride;

                vint32m1_t vs = __riscv_vlse32_v_i32m1(sp, byte_stride, vl);
                vint32m1_t vo = __riscv_vlse32_v_i32m1(op, byte_stride, vl);
                vint32m1_t vdiff = __riscv_vsub_vx_i32m1(vs, avg, vl);

                vbool32_t mpos = __riscv_vmsgt_vx_i32m1_b32(vdiff, threshold, vl);
                vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vdiff, neg_threshold, vl);

                vint32m1_t vadd = __riscv_vadd_vv_i32m1(vo, vdiff, vl);
                vo = __riscv_vmerge_vvm_i32m1(vo, vadd, mpos, vl);

                vint32m1_t vhalf = __riscv_vneg_v_i32m1(vdiff, vl);
                vhalf = __riscv_vadd_vx_i32m1(vhalf, 1, vl);
                vhalf = __riscv_vsra_vx_i32m1(vhalf, 1, vl);
                vint32m1_t vsub = __riscv_vsub_vv_i32m1(vo, vhalf, vl);
                vo = __riscv_vmerge_vvm_i32m1(vo, vsub, mneg, vl);

                __riscv_vsse32_v_i32m1(op, byte_stride, vo, vl);

                vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                vint32m1_t vcnt_pos = __riscv_vmerge_vvm_i32m1(vzero, vone, mpos, vl);
                vint32m1_t vcnt_neg = __riscv_vmerge_vvm_i32m1(vzero, vone, mneg, vl);
                vint32m1_t vcnt = __riscv_vadd_vv_i32m1(vcnt_pos, vcnt_neg, vl);
                vupd = __riscv_vadd_vv_i32m1_tu(vupd, vupd, vcnt, vl);

                i += (int)vl;
            }

            vint32m1_t vupd_red = __riscv_vredsum_vs_i32m1_i32m1(vupd, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
            int32_t upd = 0;
            __riscv_vse32_v_i32m1(&upd, vupd_red, 1);
            updates += (int)upd;
        }
    }

    return updates;
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2020
 * Dataset record id: teacher::codenet_492907ebabbad4a9_variant_a::grounded_direct_v1
 * sample_id: codenet_492907ebabbad4a9_variant_a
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
long long merge_clip_stride_reduce(int *x, int *temp, int left, int right, int stride, int clip_limit) {
    int mid = left + (right - left) / 2;
    int i, j, k;
    long long acc = 0;

    if (left > right) {
        return 0;
    }

    for (i = left; i <= mid; ++i) {
        temp[i] = x[i];
    }
    for (i = mid + 1, j = right; i <= right; ++i, --j) {
        temp[i] = x[j];
    }

    i = left;
    j = right;
    for (k = left; k <= right; ++k) {
        int v;
        if (temp[i] <= temp[j]) {
            v = temp[i++];
        } else {
            v = temp[j--];
        }

        if (v > clip_limit) {
            v = clip_limit;
        } else if (v < -clip_limit) {
            v = -clip_limit;
        }

        x[k] = v;

        if (stride > 0 && ((k - left) % stride == 0)) {
            acc += v;
        }
    }

    if (stride > 0) {
        for (k = left + stride; k <= right; k += stride) {
            int d = x[k] - x[k - stride];
            if (d < 0) {
                d = -d;
            }
            acc += d;
        }
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long merge_clip_stride_reduce(int *x, int *temp, int left, int right, int stride, int clip_limit)
{
    int mid = left + (right - left) / 2;
    int i, j, k;
    long long acc = 0;

    if (left > right) {
        return 0;
    }

    {
        int n_left = mid - left + 1;
        int off = 0;
        while (off < n_left) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n_left - off));
            vint32m1_t vx = __riscv_vle32_v_i32m1(x + left + off, vl);
            __riscv_vse32_v_i32m1(temp + left + off, vx, vl);
            off += (int)vl;
        }
    }

    {
        int n_right = right - mid;
        int off = 0;
        ptrdiff_t neg_stride = -(ptrdiff_t)sizeof(int);
        while (off < n_right) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n_right - off));
            vint32m1_t vr = __riscv_vlse32_v_i32m1(x + right - off, neg_stride, vl);
            __riscv_vse32_v_i32m1(temp + mid + 1 + off, vr, vl);
            off += (int)vl;
        }
    }

    i = left;
    j = right;
    for (k = left; k <= right; ++k) {
        int v;
        if (temp[i] <= temp[j]) {
            v = temp[i++];
        } else {
            v = temp[j--];
        }

        if (v > clip_limit) {
            v = clip_limit;
        } else if (v < -clip_limit) {
            v = -clip_limit;
        }

        x[k] = v;
    }

    if (stride > 0) {
        const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
        const vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, 1);

        {
            int count = (right - left) / stride + 1;
            size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
            vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vlmax);
            vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

            const int32_t *p = (const int32_t *)(x + left);
            int remaining = count;
            while (remaining > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                const vint32m1_t vx = __riscv_vlse32_v_i32m1(p, byte_stride, vl);
                vacc = __riscv_vadd_vv_i64m2(vacc, __riscv_vwadd_vv_i64m2(vx, vzero32, vl), vl);
                p += (ptrdiff_t)vl * (ptrdiff_t)stride;
                remaining -= (int)vl;
            }

            const vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero64, vlmax);
            int64_t sum = 0;
            __riscv_vse64_v_i64m1(&sum, vred, 1);
            acc += (long long)sum;
        }

        if (left + stride <= right) {
            int count = (right - (left + stride)) / stride + 1;
            size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
            vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vlmax);
            vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

            const int32_t *pcur = (const int32_t *)(x + left + stride);
            const int32_t *pprev = (const int32_t *)(x + left);
            int remaining = count;

            while (remaining > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                const vint32m1_t vcur = __riscv_vlse32_v_i32m1(pcur, byte_stride, vl);
                const vint32m1_t vprev = __riscv_vlse32_v_i32m1(pprev, byte_stride, vl);

                const vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vcur, vprev, vl);
                const vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vdiff, 0, vl);
                const vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vdiff, __riscv_vneg_v_i32m1(vdiff, vl), mneg, vl);

                vacc = __riscv_vadd_vv_i64m2(vacc, __riscv_vwadd_vv_i64m2(vabs, vzero32, vl), vl);

                pcur += (ptrdiff_t)vl * (ptrdiff_t)stride;
                pprev += (ptrdiff_t)vl * (ptrdiff_t)stride;
                remaining -= (int)vl;
            }

            const vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero64, vlmax);
            int64_t sum = 0;
            __riscv_vse64_v_i64m1(&sum, vred, 1);
            acc += (long long)sum;
        }
    }

    return acc;
}

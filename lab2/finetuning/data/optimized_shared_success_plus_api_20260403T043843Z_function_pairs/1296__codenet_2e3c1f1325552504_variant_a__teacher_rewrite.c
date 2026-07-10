/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1296
 * Dataset record id: teacher::codenet_2e3c1f1325552504_variant_a::grounded_direct_v1
 * sample_id: codenet_2e3c1f1325552504_variant_a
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
long long stabilize_stride_segments(int *a, int n, int stride, int threshold) {
    if (a == 0 || n <= 0) {
        return 0;
    }
    if (stride < 1) {
        stride = 1;
    }

    for (int offset = 0; offset < stride; ++offset) {
        for (int i = offset; i + stride < n; i += stride) {
            int *left = a + i;
            int *right = left + stride;

            if (*left < *right) {
                int tmp = *left;
                *left = *right;
                *right = tmp;
            }

            int gap = *left - *right;
            if (gap > threshold) {
                *left -= (gap - threshold);
            } else if (*right < threshold) {
                *right = threshold;
            }
        }
    }

    long long sum = 0;
    for (int i = 0; i < n; ++i) {
        int v = a[i];
        if ((i % stride) == 0) {
            sum += (long long)v;
        } else if (v > threshold) {
            sum += (long long)(v - threshold);
        }
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long stabilize_stride_segments(int *a, int n, int stride, int threshold)
{
    if (a == 0 || n <= 0) {
        return 0;
    }
    if (stride < 1) {
        stride = 1;
    }

    for (int base_l = 0, base_r = stride; base_r < n; base_l += stride, base_r += stride) {
        int active = n - base_r;
        if (active > stride) {
            active = stride;
        }

        int off = 0;
        while (off < active) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(active - off));
            int *left_ptr = a + base_l + off;
            int *right_ptr = a + base_r + off;

            vint32m1_t vleft = __riscv_vle32_v_i32m1(left_ptr, vl);
            vint32m1_t vright = __riscv_vle32_v_i32m1(right_ptr, vl);

            vint32m1_t vmin = __riscv_vmin_vv_i32m1(vleft, vright, vl);
            vint32m1_t vmax = __riscv_vmax_vv_i32m1(vleft, vright, vl);
            vint32m1_t gap = __riscv_vsub_vv_i32m1(vmax, vmin, vl);

            vint32m1_t gap_minus_thr = __riscv_vsub_vx_i32m1(gap, threshold, vl);
            vint32m1_t adjust = __riscv_vmax_vx_i32m1(gap_minus_thr, 0, vl);
            vint32m1_t out_left = __riscv_vsub_vv_i32m1(vmax, adjust, vl);

            vbool32_t mask_gap = __riscv_vmsgt_vx_i32m1_b32(gap, threshold, vl);
            vint32m1_t right_max = __riscv_vmax_vx_i32m1(vmin, threshold, vl);
            vint32m1_t out_right = __riscv_vmerge_vvm_i32m1(right_max, vmin, mask_gap, vl);

            __riscv_vse32_v_i32m1(left_ptr, out_left, vl);
            __riscv_vse32_v_i32m1(right_ptr, out_right, vl);

            off += (int)vl;
        }
    }

    size_t vl = __riscv_vsetvl_e32m1((size_t)n);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vl);
    long long tail_sum = 0;

    ptrdiff_t stride_bytes = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    int count_first = (n + stride - 1) / stride;

    int k = 0;
    for (; k + (int)vl <= count_first; k += (int)vl) {
        const int *base = a + (size_t)k * (size_t)stride;
        vint32m1_t v = __riscv_vlse32_v_i32m1(base, stride_bytes, vl);
        vint64m2_t w = __riscv_vwadd_vx_i64m2(v, 0, vl);
        vacc = __riscv_vadd_vv_i64m2(vacc, w, vl);
    }
    for (; k < count_first; ++k) {
        tail_sum += (long long)a[(size_t)k * (size_t)stride];
    }

    for (int base = 0; base < n; base += stride) {
        int active = n - base;
        if (active > stride) {
            active = stride;
        }
        int len = active - 1;
        if (len <= 0) {
            continue;
        }

        const int *ptr = a + base + 1;
        int off = 0;
        for (; off + (int)vl <= len; off += (int)vl) {
            vint32m1_t v = __riscv_vle32_v_i32m1(ptr + off, vl);
            vint32m1_t diff = __riscv_vsub_vx_i32m1(v, threshold, vl);
            vint32m1_t contrib = __riscv_vmax_vx_i32m1(diff, 0, vl);
            vint64m2_t w = __riscv_vwadd_vx_i64m2(contrib, 0, vl);
            vacc = __riscv_vadd_vv_i64m2(vacc, w, vl);
        }
        for (; off < len; ++off) {
            int v = ptr[off];
            if (v > threshold) {
                tail_sum += (long long)(v - threshold);
            }
        }
    }

    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vl);
    int64_t vec_sum = 0;
    __riscv_vse64_v_i64m1(&vec_sum, vred, 1);

    return (long long)vec_sum + tail_sum;
}

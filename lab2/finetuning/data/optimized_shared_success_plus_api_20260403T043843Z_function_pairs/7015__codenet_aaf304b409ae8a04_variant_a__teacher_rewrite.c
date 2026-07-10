/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7015
 * Dataset record id: teacher::codenet_aaf304b409ae8a04_variant_a::grounded_direct_v1
 * sample_id: codenet_aaf304b409ae8a04_variant_a
 * split: val
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
long long fuse_segments_stride_reduce(int *data, int left, int mid, int right, int *scratch, int stride, int clamp) {
    if (data == 0 || scratch == 0 || left < 0 || right < left) {
        return 0;
    }
    if (mid < left - 1) {
        mid = left - 1;
    }
    if (mid > right) {
        mid = right;
    }
    if (stride <= 0) {
        stride = 1;
    }
    if (clamp < 0) {
        clamp = -clamp;
    }

    int i = left;
    int j = mid + 1;
    int k = left;

    while (i <= mid && j <= right) {
        int lv = data[i];
        int rv = data[j];
        int choose_left = (lv <= rv);
        if (((k - left) & 1) != 0 && lv == rv) {
            choose_left = 0;
        }

        if (choose_left) {
            scratch[k] = lv;
            i++;
        } else {
            scratch[k] = rv;
            j++;
        }
        k++;
    }

    while (i <= mid) {
        scratch[k] = data[i] - (i - left);
        i++;
        k++;
    }

    while (j <= right) {
        scratch[k] = data[j] + (right - j);
        j++;
        k++;
    }

    k = left;
    while (k <= right) {
        int v = scratch[k];
        if (v > clamp) {
            v = clamp;
        } else if (v < -clamp) {
            v = -clamp;
        }
        data[k] = v;
        k++;
    }

    long long acc = 0;
    for (k = left; k <= right; k += stride) {
        int v = data[k];
        if (v >= 0) {
            acc += v;
        } else {
            acc -= v;
        }
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long fuse_segments_stride_reduce(int *data, int left, int mid, int right, int *scratch, int stride, int clamp) {
    if (data == 0 || scratch == 0 || left < 0 || right < left) {
        return 0;
    }
    if (mid < left - 1) {
        mid = left - 1;
    }
    if (mid > right) {
        mid = right;
    }
    if (stride <= 0) {
        stride = 1;
    }
    if (clamp < 0) {
        clamp = -clamp;
    }

    {
        int i = left;
        int j = mid + 1;
        int k = left;

        while (i <= mid && j <= right) {
            int lv = data[i];
            int rv = data[j];
            int choose_left = (lv <= rv);
            if (((k - left) & 1) != 0 && lv == rv) {
                choose_left = 0;
            }

            if (choose_left) {
                scratch[k] = lv;
                i++;
            } else {
                scratch[k] = rv;
                j++;
            }
            k++;
        }

        while (i <= mid) {
            scratch[k] = data[i] - (i - left);
            i++;
            k++;
        }

        while (j <= right) {
            scratch[k] = data[j] + (right - j);
            j++;
            k++;
        }
    }

    {
        const int neg_clamp = -clamp;
        int k = left;
        while (k <= right) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(right - k + 1));
            vint32m1_t v = __riscv_vle32_v_i32m1(&scratch[k], vl);
            v = __riscv_vmax_vx_i32m1(v, neg_clamp, vl);
            v = __riscv_vmin_vx_i32m1(v, clamp, vl);
            __riscv_vse32_v_i32m1(&data[k], v, vl);
            k += (int)vl;
        }
    }

    long long acc;
    {
        size_t vlmax64 = __riscv_vsetvl_e64m1((size_t)-1);
        vint64m1_t vacc = __riscv_vmv_v_x_i64m1(0, vlmax64);

        ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
        int k = left;
        while (k <= right) {
            int remaining = (right - k) / stride + 1;
            size_t vl = __riscv_vsetvl_e32mf2((size_t)remaining);

            vint32mf2_t v = __riscv_vlse32_v_i32mf2(&data[k], byte_stride, vl);
            vint32mf2_t vneg = __riscv_vneg_v_i32mf2(v, vl);
            vint32mf2_t vabs = __riscv_vmax_vv_i32mf2(v, vneg, vl);
            vint32mf2_t vone = __riscv_vmv_v_x_i32mf2(1, vl);

            vacc = __riscv_vwmacc_vv_i64m1(vacc, vabs, vone, vl);
            k += (int)(vl * (size_t)stride);
        }

        size_t vlred = __riscv_vsetvl_e64m1((size_t)-1);
        vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vlred);
        vint64m1_t vsum = __riscv_vredsum_vs_i64m1_i64m1(vacc, vzero, vlred);
        acc = (long long)__riscv_vmv_x_s_i64m1_i64(vsum);
    }

    return acc;
}

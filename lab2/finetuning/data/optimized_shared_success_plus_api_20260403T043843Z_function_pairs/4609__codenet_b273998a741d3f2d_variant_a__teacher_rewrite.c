/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4609
 * Dataset record id: teacher::codenet_b273998a741d3f2d_variant_a::grounded_direct_v1
 * sample_id: codenet_b273998a741d3f2d_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int partition_weighted_stride(int *arr, int n, int pivot, int stride, long long *left_score, long long *right_score) {
    if (arr == 0 || n <= 0) {
        if (left_score) *left_score = 0;
        if (right_score) *right_score = 0;
        return -1;
    }

    if (stride < 1) stride = 1;

    int i = -1;
    int j = n;
    while (1) {
        do {
            i++;
        } while (i < n && arr[i] < pivot);

        do {
            j--;
        } while (j >= 0 && arr[j] > pivot);

        if (i >= j) {
            break;
        }

        int t = arr[i];
        arr[i] = arr[j];
        arr[j] = t;
    }

    long long l = 0;
    long long r = 0;

    int k = 0;
    while (k <= j && k < n) {
        int v = *(arr + k);
        if (v <= pivot) {
            l += v;
        } else {
            l -= (v - pivot);
        }
        k += stride;
    }

    k = j + 1;
    while (k < n) {
        int v = arr[k];
        if (v >= pivot) {
            r += v;
        } else {
            r -= (pivot - v);
        }
        k += stride;
    }

    if (left_score) *left_score = l;
    if (right_score) *right_score = r;

    return j;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int partition_weighted_stride(int *arr, int n, int pivot, int stride, long long *left_score, long long *right_score)
{
    if (arr == 0 || n <= 0) {
        if (left_score) *left_score = 0;
        if (right_score) *right_score = 0;
        return -1;
    }

    if (stride < 1) stride = 1;

    int i = -1;
    int j = n;
    while (1) {
        do {
            i++;
        } while (i < n && arr[i] < pivot);

        do {
            j--;
        } while (j >= 0 && arr[j] > pivot);

        if (i >= j) {
            break;
        }

        int t = arr[i];
        arr[i] = arr[j];
        arr[j] = t;
    }

    long long l = 0;
    long long r = 0;

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    if (j >= 0) {
        int last = j;
        if (last >= n) {
            last = n - 1;
        }

        int count = last / stride + 1;
        size_t vlmax = __riscv_vsetvl_e64m1((size_t)count);
        vint64m1_t vacc = __riscv_vmv_v_x_i64m1(0, vlmax);

        const int *p = arr;
        int remain = count;
        while (remain > 0) {
            size_t vl = __riscv_vsetvl_e32mf2((size_t)remain);
            vint32mf2_t v32 = __riscv_vlse32_v_i32mf2((const int32_t *)p, byte_stride, vl);
            vint64m1_t v64 = __riscv_vsext_vf2_i64m1(v32, vl);

            vbool64_t mgt = __riscv_vmsgt_vx_i32mf2_b64(v32, pivot, vl);
            vint64m1_t vpiv = __riscv_vmv_v_x_i64m1((long long)pivot, vl);
            vint64m1_t valt = __riscv_vsub_vv_i64m1(vpiv, v64, vl);
            vint64m1_t vcontrib = __riscv_vmerge_vvm_i64m1(v64, valt, mgt, vl);

            vacc = __riscv_vadd_vv_i64m1(vacc, vcontrib, vl);
            p += (ptrdiff_t)vl * (ptrdiff_t)stride;
            remain -= (int)vl;
        }

        vint64m1_t vinit = __riscv_vmv_v_x_i64m1(0, vlmax);
        vint64m1_t vsum = __riscv_vredsum_vs_i64m1_i64m1(vacc, vinit, vlmax);
        l = (long long)__riscv_vmv_x_s_i64m1_i64(vsum);
    }

    {
        int start = j + 1;
        if (start < 0) {
            start = 0;
        }

        if (start < n) {
            int count = ((n - 1 - start) / stride) + 1;
            size_t vlmax = __riscv_vsetvl_e64m1((size_t)count);
            vint64m1_t vacc = __riscv_vmv_v_x_i64m1(0, vlmax);

            const int *p = arr + start;
            int remain = count;
            while (remain > 0) {
                size_t vl = __riscv_vsetvl_e32mf2((size_t)remain);
                vint32mf2_t v32 = __riscv_vlse32_v_i32mf2((const int32_t *)p, byte_stride, vl);
                vint64m1_t v64 = __riscv_vsext_vf2_i64m1(v32, vl);

                vbool64_t mlt = __riscv_vmslt_vx_i32mf2_b64(v32, pivot, vl);
                vint64m1_t vpiv = __riscv_vmv_v_x_i64m1((long long)pivot, vl);
                vint64m1_t valt = __riscv_vsub_vv_i64m1(v64, vpiv, vl);
                vint64m1_t vcontrib = __riscv_vmerge_vvm_i64m1(v64, valt, mlt, vl);

                vacc = __riscv_vadd_vv_i64m1(vacc, vcontrib, vl);
                p += (ptrdiff_t)vl * (ptrdiff_t)stride;
                remain -= (int)vl;
            }

            vint64m1_t vinit = __riscv_vmv_v_x_i64m1(0, vlmax);
            vint64m1_t vsum = __riscv_vredsum_vs_i64m1_i64m1(vacc, vinit, vlmax);
            r = (long long)__riscv_vmv_x_s_i64m1_i64(vsum);
        }
    }

    if (left_score) *left_score = l;
    if (right_score) *right_score = r;

    return j;
}

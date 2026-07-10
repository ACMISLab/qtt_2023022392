/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4453
 * Dataset record id: teacher::codenet_abf34b3fd0e43cf6_variant_a::grounded_direct_v1
 * sample_id: codenet_abf34b3fd0e43cf6_variant_a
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
long long stride_insertion_clip_reduce(int *arr, int n, int stride, int clip_limit)
{
    if (arr == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }
    if (stride > n) {
        stride = n;
    }
    if (clip_limit < 0) {
        clip_limit = 0;
    }

    int shifts = 0;
    for (int lane = 0; lane < stride; ++lane) {
        for (int i = lane + stride; i < n; i += stride) {
            int key = *(arr + i);
            int j = i - stride;
            while (j >= lane && *(arr + j) > key) {
                *(arr + j + stride) = *(arr + j);
                j -= stride;
                ++shifts;
            }
            *(arr + j + stride) = key;
        }
    }

    long long score = 0;
    for (int i = 0; i < n; ++i) {
        int v = arr[i];

        if (v > clip_limit) {
            v = clip_limit;
            arr[i] = v;
        } else if (v < -clip_limit) {
            v = -clip_limit;
            arr[i] = v;
        }

        if (i > 0 && arr[i] < arr[i - 1]) {
            arr[i] = (arr[i] + arr[i - 1]) / 2;
            v = arr[i];
        }

        if ((i % stride) == 0) {
            score += (long long)v * (i + 1);
        } else {
            score -= v;
        }
    }

    return score + shifts;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long stride_insertion_clip_reduce(int *arr, int n, int stride, int clip_limit)
{
    if (arr == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }
    if (stride > n) {
        stride = n;
    }
    if (clip_limit < 0) {
        clip_limit = 0;
    }

    int shifts = 0;
    for (int lane = 0; lane < stride; ++lane) {
        for (int i = lane + stride; i < n; i += stride) {
            int key = arr[i];
            int j = i - stride;
            while (j >= lane && arr[j] > key) {
                arr[j + stride] = arr[j];
                j -= stride;
                ++shifts;
            }
            arr[j + stride] = key;
        }
    }

    {
        int i = 0;
        int lower = -clip_limit;
        while (i < n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            vint32m1_t v = __riscv_vle32_v_i32m1(arr + i, vl);
            vbool32_t m_hi = __riscv_vmsgt_vx_i32m1_b32(v, clip_limit, vl);
            v = __riscv_vmerge_vxm_i32m1(v, clip_limit, m_hi, vl);
            vbool32_t m_lo = __riscv_vmslt_vx_i32m1_b32(v, lower, vl);
            v = __riscv_vmerge_vxm_i32m1(v, lower, m_lo, vl);
            __riscv_vse32_v_i32m1(arr + i, v, vl);
            i += (int)vl;
        }
    }

    for (int i = 1; i < n; ++i) {
        if (arr[i] < arr[i - 1]) {
            arr[i] = (arr[i] + arr[i - 1]) / 2;
        }
    }

    long long sum_all = 0;
    {
        size_t count = (size_t)n;
        size_t vl = __riscv_vsetvl_e32m1(count);
        size_t vec_count = count - (count % vl);

        vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vl);
        for (size_t idx = 0; idx < vec_count; idx += vl) {
            vint32m1_t v32 = __riscv_vle32_v_i32m1(arr + idx, vl);
            vint64m2_t v64 = __riscv_vsext_vf2_i64m2(v32, vl);
            vacc = __riscv_vadd_vv_i64m2(vacc, v64, vl);
        }

        vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, (size_t)1);
        vint64m1_t vres = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vl);
        int64_t sum64 = 0;
        __riscv_vse64_v_i64m1(&sum64, vres, (size_t)1);
        sum_all = (long long)sum64;

        for (size_t idx = vec_count; idx < count; ++idx) {
            sum_all += (long long)arr[idx];
        }
    }

    long long extra = 0;
    for (int i = 0; i < n; i += stride) {
        extra += (long long)arr[i] * (long long)(i + 2);
    }

    return (-sum_all + extra) + shifts;
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4123
 * Dataset record id: teacher::codenet_9e551649446eb8d6_variant_a::grounded_direct_v1
 * sample_id: codenet_9e551649446eb8d6_variant_a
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
int pivot_stride_penalty(int *data, int left, int right, int stride, long *score_out)
{
    if (data == 0 || score_out == 0 || left < 0 || right < left || stride <= 0) {
        return -1;
    }

    if (left == right) {
        *score_out = (long)data[left];
        return left;
    }

    int pivot = data[left];
    int i = left;
    int j = right + 1;

    while (1) {
        do {
            i++;
        } while (i <= right && data[i] < pivot);

        do {
            j--;
        } while (j >= left && data[j] > pivot);

        if (i >= j) {
            break;
        }

        int tmp = data[i];
        data[i] = data[j];
        data[j] = tmp;
    }

    data[left] = data[j];
    data[j] = pivot;

    long score = 0;
    int k = left;
    while (k <= right) {
        int v = *(data + k);
        if (k < j) {
            score += (v <= pivot) ? (long)v : (long)(v - pivot);
        } else if (k > j) {
            score += (v >= pivot) ? (long)v : (long)(pivot - v);
        } else {
            score += (long)pivot;
        }
        k += stride;
    }

    *score_out = score;
    return j;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int pivot_stride_penalty(int *data, int left, int right, int stride, long *score_out)
{
    if (data == 0 || score_out == 0 || left < 0 || right < left || stride <= 0) {
        return -1;
    }

    if (left == right) {
        *score_out = (long)data[left];
        return left;
    }

    int pivot = data[left];
    int i = left;
    int j = right + 1;

    while (1) {
        do {
            i++;
        } while (i <= right && data[i] < pivot);

        do {
            j--;
        } while (j >= left && data[j] > pivot);

        if (i >= j) {
            break;
        }

        int tmp = data[i];
        data[i] = data[j];
        data[j] = tmp;
    }

    data[left] = data[j];
    data[j] = pivot;

    long score = 0;
    int count = (right - left) / stride + 1;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    int delta = j - left;
    int t_ge = 0;
    if (delta > 0) {
        t_ge = (delta + stride - 1) / stride;
    }
    if (t_ge > count) {
        t_ge = count;
    }

    int t_eq = -1;
    if ((delta % stride) == 0) {
        int te = delta / stride;
        if (te >= 0 && te < count) {
            t_eq = te;
        }
    }
    int start_gt = (t_eq >= 0) ? (t_eq + 1) : t_ge;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vint64m2_t vacc64 = __riscv_vmv_v_x_i64m2(0, vlmax);

    size_t t = 0;
    size_t len_lt = (size_t)t_ge;
    size_t full_lt = (len_lt / vlmax) * vlmax;
    while (t < full_lt) {
        const int *base = data + (size_t)left + t * (size_t)stride;
        vint32m1_t vv = __riscv_vlse32_v_i32m1(base, byte_stride, vlmax);
        vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(vv, pivot, vlmax);
        vint32m1_t v_sub = __riscv_vsub_vx_i32m1(vv, pivot, vlmax);
        vint32m1_t v_contrib = __riscv_vmerge_vvm_i32m1(vv, v_sub, m_gt, vlmax);
        vint64m2_t v_contrib64 = __riscv_vwadd_vx_i64m2(v_contrib, 0, vlmax);
        vacc64 = __riscv_vadd_vv_i64m2(vacc64, v_contrib64, vlmax);
        t += vlmax;
    }
    while (t < len_lt) {
        size_t idx = (size_t)left + t * (size_t)stride;
        int v = data[idx];
        score += (v <= pivot) ? (long)v : (long)(v - pivot);
        t++;
    }

    if (t_eq >= 0) {
        score += (long)pivot;
    }

    t = (size_t)start_gt;
    size_t end = (size_t)count;
    size_t len_gt = end - t;
    size_t full_gt = (len_gt / vlmax) * vlmax;
    size_t end_full_gt = t + full_gt;
    while (t < end_full_gt) {
        const int *base = data + (size_t)left + t * (size_t)stride;
        vint32m1_t vv = __riscv_vlse32_v_i32m1(base, byte_stride, vlmax);
        vbool32_t m_lt = __riscv_vmslt_vx_i32m1_b32(vv, pivot, vlmax);
        vint32m1_t vpiv = __riscv_vmv_v_x_i32m1(pivot, vlmax);
        vint32m1_t v_diff = __riscv_vsub_vv_i32m1(vpiv, vv, vlmax);
        vint32m1_t v_contrib = __riscv_vmerge_vvm_i32m1(vv, v_diff, m_lt, vlmax);
        vint64m2_t v_contrib64 = __riscv_vwadd_vx_i64m2(v_contrib, 0, vlmax);
        vacc64 = __riscv_vadd_vv_i64m2(vacc64, v_contrib64, vlmax);
        t += vlmax;
    }
    while (t < end) {
        size_t idx = (size_t)left + t * (size_t)stride;
        int v = data[idx];
        score += (v >= pivot) ? (long)v : (long)(pivot - v);
        t++;
    }

    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc64, vzero, vlmax);
    score += (long)__riscv_vmv_x_s_i64m1_i64(vred);

    *score_out = score;
    return j;
}

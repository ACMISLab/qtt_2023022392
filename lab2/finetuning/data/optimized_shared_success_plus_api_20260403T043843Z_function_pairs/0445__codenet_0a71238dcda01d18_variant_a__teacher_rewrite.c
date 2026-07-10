/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0445
 * Dataset record id: teacher::codenet_0a71238dcda01d18_variant_a::grounded_direct_v1
 * sample_id: codenet_0a71238dcda01d18_variant_a
 * split: train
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
int trace_left_stride_reduce(const int *arr, int n, int start, int stride, int gate, long long *reduced_sum) {
    if (arr == 0 || reduced_sum == 0 || n <= 0 || stride <= 0 || start < 0 || start >= n) {
        return -1;
    }

    int idx = start;
    long long sum = arr[idx];

    while (idx - stride >= 0) {
        int left = arr[idx - stride];

        if (left >= gate) {
            sum += left;
        } else {
            sum -= (gate - left);
        }

        if (left > arr[idx]) {
            break;
        }

        idx -= stride;
    }

    *reduced_sum = sum;
    return idx;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int trace_left_stride_reduce(const int *arr, int n, int start, int stride, int gate, long long *reduced_sum)
{
    if (arr == 0 || reduced_sum == 0 || n <= 0 || stride <= 0 || start < 0 || start >= n) {
        return -1;
    }

    int idx = start;
    long long sum = (long long)arr[idx];

    const ptrdiff_t stride_bytes = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    while (idx - stride >= 0) {
        int max_elems = idx / stride + 1;
        if (max_elems <= 1) {
            break;
        }

        size_t vl = __riscv_vsetvl_e32mf2((size_t)max_elems);
        if (vl <= 1) {
            break;
        }
        size_t vl_pairs = vl - 1;

        vint32mf2_t vseq = __riscv_vlse32_v_i32mf2(arr + idx, -stride_bytes, vl);
        vint32mf2_t vleft = __riscv_vslidedown_vx_i32mf2(vseq, 1, vl);

        vbool64_t mviol = __riscv_vmsgt_vv_i32mf2_b64(vleft, vseq, vl_pairs);
        if (__riscv_vcpop_m_b64(mviol, vl_pairs) != 0) {
            break;
        }

        vint32mf2_t vdelta = __riscv_vsub_vx_i32mf2(vleft, gate, vl_pairs);
        vbool64_t mge = __riscv_vmsge_vx_i32mf2_b64(vleft, gate, vl_pairs);
        vdelta = __riscv_vadd_vx_i32mf2_m(mge, vdelta, gate, vl_pairs);

        vint64m1_t wdelta = __riscv_vwadd_vx_i64m1(vdelta, 0, vl_pairs);
        vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vl_pairs);
        vint64m1_t vred = __riscv_vredsum_vs_i64m1_i64m1(wdelta, vzero, vl_pairs);
        sum += (long long)__riscv_vmv_x_s_i64m1_i64(vred);

        idx -= (int)vl_pairs * stride;
    }

    while (idx - stride >= 0) {
        int left = arr[idx - stride];

        if (left >= gate) {
            sum += (long long)left;
        } else {
            sum -= (long long)(gate - left);
        }

        if (left > arr[idx]) {
            break;
        }

        idx -= stride;
    }

    *reduced_sum = sum;
    return idx;
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0449
 * Dataset record id: teacher::codenet_0a9a3c8230c0bf17_variant_a::grounded_direct_v1
 * sample_id: codenet_0a9a3c8230c0bf17_variant_a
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
int split_reduce_preorder(const int *preorder, int preorder_size, int stride, long long *left_sum, long long *right_sum, int *cross_count)
{
    int left_ptr;
    int i;
    int pivot;

    if (preorder == NULL || left_sum == NULL || right_sum == NULL || cross_count == NULL || preorder_size <= 0) {
        return -1;
    }
    if (stride <= 0) {
        stride = 1;
    }

    pivot = preorder[0];
    left_ptr = 1;
    while (left_ptr < preorder_size && preorder[left_ptr] < pivot) {
        left_ptr++;
    }

    *left_sum = 0;
    *right_sum = 0;
    *cross_count = 0;

    i = 1;
    while (i < preorder_size) {
        int v = *(preorder + i);

        if (((i - 1) % stride) == 0) {
            if (i < left_ptr) {
                *left_sum += (v >= 0) ? v : -v;
            } else {
                *right_sum += (v >= pivot) ? v : (pivot - v);
            }
        }

        if (i < left_ptr) {
            if (v >= pivot) {
                (*cross_count)++;
            }
        } else {
            if (v < pivot) {
                (*cross_count)++;
            }
        }

        i++;
    }

    return left_ptr;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int split_reduce_preorder(const int *preorder, int preorder_size, int stride, long long *left_sum, long long *right_sum, int *cross_count)
{
    if (preorder == NULL || left_sum == NULL || right_sum == NULL || cross_count == NULL || preorder_size <= 0) {
        return -1;
    }
    if (stride <= 0) {
        stride = 1;
    }

    const int pivot = preorder[0];
    int left_ptr = 1;
    while (left_ptr < preorder_size && preorder[left_ptr] < pivot) {
        left_ptr++;
    }

    long long left_acc = 0;
    long long right_acc = 0;
    int cross = 0;

    // cross_count for left side: count of v >= pivot in [1, left_ptr)
    for (int i = 1; i < left_ptr; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(left_ptr - i));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(preorder + i), vl);
        vbool32_t ge = __riscv_vmsge_vx_i32m1_b32(v, pivot, vl);
        cross += (int)__riscv_vcpop_m_b32(ge, vl);
        i += (int)vl;
    }

    // cross_count for right side: count of v < pivot in [left_ptr, preorder_size)
    for (int i = left_ptr; i < preorder_size; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(preorder_size - i));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(preorder + i), vl);
        vbool32_t lt = __riscv_vmslt_vx_i32m1_b32(v, pivot, vl);
        cross += (int)__riscv_vcpop_m_b32(lt, vl);
        i += (int)vl;
    }

    // Stride-sampled reductions (i = 1 + m * stride).
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int i = 1; i < left_ptr; ) {
        int rem = (left_ptr - i + stride - 1) / stride;
        size_t vl = __riscv_vsetvl_e32m1((size_t)rem);

        vint32m1_t v = __riscv_vlse32_v_i32m1((const int32_t *)(preorder + i), byte_stride, vl);
        vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(v, 0, vl);
        vint32m1_t v_abs = __riscv_vmerge_vvm_i32m1(v, __riscv_vneg_v_i32m1(v, vl), m_neg, vl);
        vint64m2_t v_abs64 = __riscv_vwadd_vx_i64m2(v_abs, 0, vl);

        vint64m1_t v_zero = __riscv_vmv_v_x_i64m1(0, 1);
        vint64m1_t v_sum = __riscv_vredsum_vs_i64m2_i64m1(v_abs64, v_zero, vl);
        left_acc += (long long)__riscv_vmv_x_s_i64m1_i64(v_sum);

        i += (int)vl * stride;
    }

    int start_right = 1 + ((left_ptr - 1 + stride - 1) / stride) * stride;
    for (int i = start_right; i < preorder_size; ) {
        int rem = (preorder_size - i + stride - 1) / stride;
        size_t vl = __riscv_vsetvl_e32m1((size_t)rem);

        vint32m1_t v = __riscv_vlse32_v_i32m1((const int32_t *)(preorder + i), byte_stride, vl);
        vbool32_t m_ge = __riscv_vmsge_vx_i32m1_b32(v, pivot, vl);
        vint32m1_t diff = __riscv_vrsub_vx_i32m1(v, pivot, vl);
        vint32m1_t contrib = __riscv_vmerge_vvm_i32m1(diff, v, m_ge, vl);
        vint64m2_t v_contrib64 = __riscv_vwadd_vx_i64m2(contrib, 0, vl);

        vint64m1_t v_zero = __riscv_vmv_v_x_i64m1(0, 1);
        vint64m1_t v_sum = __riscv_vredsum_vs_i64m2_i64m1(v_contrib64, v_zero, vl);
        right_acc += (long long)__riscv_vmv_x_s_i64m1_i64(v_sum);

        i += (int)vl * stride;
    }

    if (left_sum == right_sum) {
        *left_sum = left_acc + right_acc;
    } else {
        *left_sum = left_acc;
        *right_sum = right_acc;
    }
    *cross_count = cross;

    return left_ptr;
}

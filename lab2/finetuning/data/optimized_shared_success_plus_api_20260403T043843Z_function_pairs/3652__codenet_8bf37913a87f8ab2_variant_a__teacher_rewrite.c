/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3652
 * Dataset record id: teacher::codenet_8bf37913a87f8ab2_variant_a::grounded_direct_v1
 * sample_id: codenet_8bf37913a87f8ab2_variant_a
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
long long stride_partition_energy(int *a, int n, int pivot, int stride, int bias)
{
    if (a == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int left = 0;
    int scan = 0;
    int right = n - 1;

    while (scan <= right) {
        int v = a[scan];
        if (v < pivot) {
            int tmp = a[left];
            a[left] = a[scan];
            a[scan] = tmp;
            left++;
            scan++;
        } else if (v > pivot) {
            int tmp = a[right];
            a[right] = a[scan];
            a[scan] = tmp;
            right--;
        } else {
            scan++;
        }
    }

    long long energy = 0;
    for (int i = 0; i < n; i += stride) {
        int *p = a + i;
        int v = *p;

        if (i < left) {
            v += bias;
            *p = v;
        } else if (i > right) {
            v -= bias;
            *p = v;
        }

        if (v >= pivot) {
            energy += (long long)(v - pivot);
        } else {
            energy += (long long)(pivot - v);
        }
    }

    return energy + (long long)left - (long long)(n - 1 - right);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long stride_partition_energy(int *a, int n, int pivot, int stride, int bias)
{
    if (a == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int left = 0;
    int scan = 0;
    int right = n - 1;

    while (scan <= right) {
        int v = a[scan];
        if (v < pivot) {
            int tmp = a[left];
            a[left] = a[scan];
            a[scan] = tmp;
            left++;
            scan++;
        } else if (v > pivot) {
            int tmp = a[right];
            a[right] = a[scan];
            a[scan] = tmp;
            right--;
        } else {
            scan++;
        }
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    int total_steps = (n - 1) / stride + 1;
    int left_steps = 0;
    if (left > 0) {
        left_steps = (left + stride - 1) / stride;
        if (left_steps > total_steps) {
            left_steps = total_steps;
        }
    }

    int mid_end_steps = 0;
    if (right >= 0) {
        mid_end_steps = right / stride + 1;
        if (mid_end_steps > total_steps) {
            mid_end_steps = total_steps;
        }
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)total_steps);
    vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vlmax);

    int step = 0;

    while (step < left_steps) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(left_steps - step));
        int *base = a + (ptrdiff_t)step * (ptrdiff_t)stride;
        vint32m1_t vv = __riscv_vlse32_v_i32m1(base, byte_stride, vl);
        vv = __riscv_vadd_vx_i32m1(vv, bias, vl);
        __riscv_vsse32_v_i32m1(base, byte_stride, vv, vl);
        vint32m1_t diff = __riscv_vsub_vx_i32m1(vv, pivot, vl);
        vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(diff, 0, vl);
        vint32m1_t negdiff = __riscv_vneg_v_i32m1(diff, vl);
        vint32m1_t adiff = __riscv_vmerge_vvm_i32m1(diff, negdiff, mneg, vl);
        vint64m2_t wadiff = __riscv_vwadd_vx_i64m2(adiff, 0, vl);
        vsum = __riscv_vadd_vv_i64m2_tu(vsum, vsum, wadiff, vl);

        step += (int)vl;
    }

    while (step < mid_end_steps) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(mid_end_steps - step));
        int *base = a + (ptrdiff_t)step * (ptrdiff_t)stride;
        vint32m1_t vv = __riscv_vlse32_v_i32m1(base, byte_stride, vl);
        vint32m1_t diff = __riscv_vsub_vx_i32m1(vv, pivot, vl);
        vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(diff, 0, vl);
        vint32m1_t negdiff = __riscv_vneg_v_i32m1(diff, vl);
        vint32m1_t adiff = __riscv_vmerge_vvm_i32m1(diff, negdiff, mneg, vl);
        vint64m2_t wadiff = __riscv_vwadd_vx_i64m2(adiff, 0, vl);
        vsum = __riscv_vadd_vv_i64m2_tu(vsum, vsum, wadiff, vl);

        step += (int)vl;
    }

    while (step < total_steps) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total_steps - step));
        int *base = a + (ptrdiff_t)step * (ptrdiff_t)stride;
        vint32m1_t vv = __riscv_vlse32_v_i32m1(base, byte_stride, vl);
        vv = __riscv_vsub_vx_i32m1(vv, bias, vl);
        __riscv_vsse32_v_i32m1(base, byte_stride, vv, vl);
        vint32m1_t diff = __riscv_vsub_vx_i32m1(vv, pivot, vl);
        vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(diff, 0, vl);
        vint32m1_t negdiff = __riscv_vneg_v_i32m1(diff, vl);
        vint32m1_t adiff = __riscv_vmerge_vvm_i32m1(diff, negdiff, mneg, vl);
        vint64m2_t wadiff = __riscv_vwadd_vx_i64m2(adiff, 0, vl);
        vsum = __riscv_vadd_vv_i64m2_tu(vsum, vsum, wadiff, vl);

        step += (int)vl;
    }

    vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(vsum, __riscv_vmv_v_x_i64m1(0, 1), vlmax);
    long long energy = __riscv_vmv_x_s_i64m1_i64(red);

    return energy + (long long)left - (long long)(n - 1 - right);
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1230
 * Dataset record id: teacher::codenet_2b7d92fed2748ec6_variant_a::grounded_direct_v1
 * sample_id: codenet_2b7d92fed2748ec6_variant_a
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
int strided_threshold_reduce(const int *data, int length, int stride, int threshold, int *flags, int *sum_out) {
    if (data == 0 || flags == 0 || sum_out == 0 || length <= 0 || stride <= 0) {
        return -1;
    }

    int total = 0;
    int selected = 0;
    int start = stride - 1;

    while (start < length) {
        int idx = start;
        while (idx < length) {
            int value = data[idx];
            if (value >= threshold) {
                flags[idx] = 1;
                total += value;
                selected++;
            } else if (flags[idx] != 0) {
                flags[idx] = 0;
            }
            idx += stride;
        }

        start += stride;
        while (start < length && flags[start] != 0) {
            start++;
        }
    }

    *sum_out = total;
    return selected;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int strided_threshold_reduce(const int *data, int length, int stride, int threshold, int *flags, int *sum_out)
{
    if (data == 0 || flags == 0 || sum_out == 0 || length <= 0 || stride <= 0) {
        return -1;
    }

    int start = stride - 1;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, vlmax);

    while (start < length) {
        int idx = start;
        while (idx < length) {
            int remaining = (length - idx + stride - 1) / stride;
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

            vint32m1_t vdata = __riscv_vlse32_v_i32m1(data + idx, byte_stride, vl);
            vbool32_t msel = __riscv_vmsge_vx_i32m1_b32(vdata, threshold, vl);

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);

            vint32m1_t vsel = __riscv_vmerge_vvm_i32m1(vzero, vdata, msel, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vsel, vl);

            vint32m1_t vincr = __riscv_vmerge_vvm_i32m1(vzero, vone, msel, vl);
            vcnt = __riscv_vadd_vv_i32m1(vcnt, vincr, vl);

            vint32m1_t vflag = __riscv_vmerge_vvm_i32m1(vzero, vone, msel, vl);
            __riscv_vsse32_v_i32m1(flags + idx, byte_stride, vflag, vl);

            idx += (int)vl * stride;
        }

        start += stride;
        while (start < length && flags[start] != 0) {
            start++;
        }
    }

    vint32m1_t vzero_red = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vsum_red = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero_red, vlmax);
    vint32m1_t vcnt_red = __riscv_vredsum_vs_i32m1_i32m1(vcnt, vzero_red, vlmax);

    *sum_out = __riscv_vmv_x_s_i32m1_i32(vsum_red);
    return __riscv_vmv_x_s_i32m1_i32(vcnt_red);
}

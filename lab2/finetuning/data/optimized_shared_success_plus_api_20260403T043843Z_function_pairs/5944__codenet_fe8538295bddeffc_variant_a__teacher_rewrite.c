/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5944
 * Dataset record id: teacher::codenet_fe8538295bddeffc_variant_a::grounded_direct_v1
 * sample_id: codenet_fe8538295bddeffc_variant_a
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
int locate_and_adjust_strided(int *data, int n, int stride, int target, int delta, int *sum_out) {
    if (data == 0 || sum_out == 0 || n <= 0 || stride <= 0) {
        return -1;
    }

    int first_match = -1;
    int sum = 0;

    for (int i = 0; i < n; ++i) {
        int idx = i * stride;
        int v = data[idx];

        if (v == target) {
            if (first_match < 0) {
                first_match = i;
            }
            v += delta;
        } else if (v < target) {
            v -= 1;
        } else {
            v += 1;
        }

        data[idx] = v;
        sum += v;
    }

    *sum_out = sum;
    return first_match;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int locate_and_adjust_strided(int *data, int n, int stride, int target, int delta, int *sum_out)
{
    if (data == 0 || sum_out == 0 || n <= 0 || stride <= 0) {
        return -1;
    }

    int first_match = -1;

    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        int32_t *base_ptr = (int32_t *)(data + (ptrdiff_t)i * (ptrdiff_t)stride);

        vint32m1_t v = __riscv_vlse32_v_i32m1((const int32_t *)base_ptr, byte_stride, vl);

        vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(v, (int32_t)target, vl);
        vbool32_t mlt = __riscv_vmslt_vx_i32m1_b32(v, (int32_t)target, vl);

        if (first_match < 0) {
            long first = __riscv_vfirst_m_b32(meq, vl);
            if (first >= 0) first_match = i + (int)first;
        }

        vint32m1_t vnew = __riscv_vadd_vx_i32m1(v, 1, vl);
        vint32m1_t vlt = __riscv_vadd_vx_i32m1(v, -1, vl);
        vnew = __riscv_vmerge_vvm_i32m1(vnew, vlt, mlt, vl);
        vint32m1_t veq = __riscv_vadd_vx_i32m1(v, (int32_t)delta, vl);
        vnew = __riscv_vmerge_vvm_i32m1(vnew, veq, meq, vl);

        __riscv_vsse32_v_i32m1(base_ptr, byte_stride, vnew, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vnew, vl);

        i += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    *sum_out = (int)__riscv_vmv_x_s_i32m1_i32(vsum);
    return first_match;
}

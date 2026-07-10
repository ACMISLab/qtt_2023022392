/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1175
 * Dataset record id: teacher::codenet_29efa64307babce3_variant_a::grounded_direct_v1
 * sample_id: codenet_29efa64307babce3_variant_a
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
int stride_threshold_accumulate(int *data, const int *bias, int n, int stride, int threshold)
{
    int total = 0;
    if (n <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        int idx = i * stride;
        int v = data[idx] + bias[idx];

        if (v > threshold) {
            data[idx] = v - threshold;
        } else if (v < -threshold) {
            data[idx] = v + threshold;
        } else {
            data[idx] = 0;
        }

        total += data[idx];
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_threshold_accumulate(int *data, const int *bias, int n, int stride, int threshold)
{
    if (n <= 0 || stride <= 0) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    int neg_threshold = -threshold;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        int *data_ptr = data + (ptrdiff_t)i * stride;
        const int *bias_ptr = bias + (ptrdiff_t)i * stride;

        vint32m1_t vdata = __riscv_vlse32_v_i32m1(data_ptr, byte_stride, vl);
        vint32m1_t vbias = __riscv_vlse32_v_i32m1(bias_ptr, byte_stride, vl);
        vint32m1_t vsum = __riscv_vadd_vv_i32m1(vdata, vbias, vl);

        vbool32_t mask_gt = __riscv_vmsgt_vx_i32m1_b32(vsum, threshold, vl);
        vbool32_t mask_lt = __riscv_vmslt_vx_i32m1_b32(vsum, neg_threshold, vl);
        vbool32_t mask_lt_only = __riscv_vmand_mm_b32(mask_lt, __riscv_vmnot_m_b32(mask_gt, vl), vl);

        vint32m1_t vout = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vgt = __riscv_vsub_vx_i32m1(vsum, threshold, vl);
        vint32m1_t vlt = __riscv_vadd_vx_i32m1(vsum, threshold, vl);
        vout = __riscv_vmerge_vvm_i32m1(vout, vgt, mask_gt, vl);
        vout = __riscv_vmerge_vvm_i32m1(vout, vlt, mask_lt_only, vl);

        __riscv_vsse32_v_i32m1(data_ptr, byte_stride, vout, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vout, vl);

        i += (int)vl;
    }

    vint32m1_t acc0 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, acc0, vlmax);
    int32_t tmp[1];
    __riscv_vse32_v_i32m1(tmp, red, (size_t)1);
    return (int)tmp[0];
}

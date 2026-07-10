/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3640
 * Dataset record id: teacher::codenet_8b9336fe51f34b2c_variant_a::grounded_direct_v1
 * sample_id: codenet_8b9336fe51f34b2c_variant_a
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
int reduce_masked_strided(const int *values, const unsigned char *flag, int n, int stride, int threshold, int *reduction_out) {
    if (!values || !flag || !reduction_out || n <= 0 || stride <= 0) {
        return 0;
    }

    int active_count = 0;
    int reduction = 0;

    for (int i = 0; i < n; ++i) {
        int v = values[i * stride];
        if (flag[i]) {
            reduction += v;
            ++active_count;
        } else if (v > threshold) {
            reduction += threshold;
        } else if (v < -threshold) {
            reduction -= threshold;
        } else {
            reduction += v;
        }
    }

    *reduction_out = reduction;
    return active_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_masked_strided(const int *values, const unsigned char *flag, int n, int stride, int threshold, int *reduction_out)
{
    if (!values || !flag || !reduction_out || n <= 0 || stride <= 0) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vacc_sum = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vacc_cnt = __riscv_vmv_v_x_i32m1(0, vlmax);

    const int *val_ptr = values;
    const unsigned char *flag_ptr = flag;

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t v = __riscv_vlse32_v_i32m1(val_ptr, byte_stride, vl);
        vuint8mf4_t vf = __riscv_vle8_v_u8mf4(flag_ptr, vl);
        vbool32_t mflag = __riscv_vmsne_vx_u8mf4_b32(vf, 0, vl);

        vint32m1_t contrib_unflag;
        if (threshold >= 0) {
            int neg_thr = -threshold;
            contrib_unflag = __riscv_vmax_vx_i32m1(v, neg_thr, vl);
            contrib_unflag = __riscv_vmin_vx_i32m1(contrib_unflag, threshold, vl);
        } else {
            vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(v, threshold, vl);
            contrib_unflag = __riscv_vmv_v_x_i32m1(-threshold, vl);
            contrib_unflag = __riscv_vmerge_vxm_i32m1(contrib_unflag, threshold, m_gt, vl);
        }

        vint32m1_t contrib = __riscv_vmerge_vvm_i32m1(contrib_unflag, v, mflag, vl);
        vacc_sum = __riscv_vadd_vv_i32m1(vacc_sum, contrib, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vcnt = __riscv_vmerge_vxm_i32m1(vzero, 1, mflag, vl);
        vacc_cnt = __riscv_vadd_vv_i32m1(vacc_cnt, vcnt, vl);

        val_ptr += (ptrdiff_t)vl * (ptrdiff_t)stride;
        flag_ptr += vl;
        i += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vrs_sum = __riscv_vredsum_vs_i32m1_i32m1(vacc_sum, vzero, vlmax);
    vint32m1_t vrs_cnt = __riscv_vredsum_vs_i32m1_i32m1(vacc_cnt, vzero, vlmax);

    int32_t out[1];
    size_t vl1 = __riscv_vsetvl_e32m1((size_t)1);
    __riscv_vse32_v_i32m1(out, vrs_sum, vl1);
    int reduction = (int)out[0];
    __riscv_vse32_v_i32m1(out, vrs_cnt, vl1);
    int active_count = (int)out[0];

    *reduction_out = reduction;
    return active_count;
}

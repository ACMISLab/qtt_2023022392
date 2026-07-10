/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3589
 * Dataset record id: teacher::codenet_89938193ececc64e_variant_a::grounded_direct_v1
 * sample_id: codenet_89938193ececc64e_variant_a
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
int decode_prefix_and_validate(const int *coded, const int *reference, int *decoded, int len, int stride, int tolerance)
{
    if (!coded || !reference || !decoded || len <= 0 || stride <= 0 || tolerance < 0) {
        return -1;
    }

    int acc = 0;
    for (int i = 0; i < len; ++i) {
        acc += coded[i * stride];
        decoded[i] = acc;
    }

    int total_error = 0;
    int corrected = 0;
    for (int i = 0; i < len; ++i) {
        int diff = decoded[i] - reference[i];
        if (diff < 0) {
            diff = -diff;
        }

        total_error += diff;
        if (diff > tolerance) {
            decoded[i] = reference[i];
            corrected++;
        }
    }

    return total_error + corrected;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int decode_prefix_and_validate(const int *coded, const int *reference, int *decoded, int len, int stride, int tolerance)
{
    if (!coded || !reference || !decoded || len <= 0 || stride <= 0 || tolerance < 0) {
        return -1;
    }

    int acc = 0;
    const int *cptr = coded;
    for (int i = 0; i < len; ++i) {
        acc += cptr[0];
        decoded[i] = acc;
        cptr += stride;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)len);
    vint32m1_t verr_acc = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vcorr_acc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < len; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(len - i));
        vint32m1_t vdec = __riscv_vle32_v_i32m1(decoded + i, vl);
        vint32m1_t vref = __riscv_vle32_v_i32m1(reference + i, vl);

        vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vdec, vref, vl);
        vint32m1_t vsign = __riscv_vsra_vx_i32m1(vdiff, 31, vl);
        vint32m1_t vx = __riscv_vxor_vv_i32m1(vdiff, vsign, vl);
        vint32m1_t vabs = __riscv_vsub_vv_i32m1(vx, vsign, vl);

        verr_acc = __riscv_vadd_vv_i32m1(verr_acc, vabs, vl);

        vbool32_t needs_fix = __riscv_vmsgt_vx_i32m1_b32(vabs, tolerance, vl);
        __riscv_vse32_v_i32m1_m(needs_fix, decoded + i, vref, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vinc = __riscv_vmerge_vxm_i32m1(vzero, 1, needs_fix, vl);
        vcorr_acc = __riscv_vadd_vv_i32m1(vcorr_acc, vinc, vl);

        i += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred_err = __riscv_vredsum_vs_i32m1_i32m1(verr_acc, vzero, vlmax);
    int total_error = __riscv_vmv_x_s_i32m1_i32(vred_err);

    vint32m1_t vred_corr = __riscv_vredsum_vs_i32m1_i32m1(vcorr_acc, vzero, vlmax);
    int corrected = __riscv_vmv_x_s_i32m1_i32(vred_corr);

    return total_error + corrected;
}

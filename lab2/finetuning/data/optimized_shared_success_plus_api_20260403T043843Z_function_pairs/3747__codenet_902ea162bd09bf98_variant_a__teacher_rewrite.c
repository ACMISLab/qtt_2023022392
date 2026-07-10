/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3747
 * Dataset record id: teacher::codenet_902ea162bd09bf98_variant_a::grounded_direct_v1
 * sample_id: codenet_902ea162bd09bf98_variant_a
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
int strided_positive_prefix_sum(const int *input, int n, int stride, int clamp, int *output)
{
    if (input == 0 || output == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int clamp_limit = clamp < 0 ? 0 : clamp;
    int reduced_sum = 0;

    for (int i = 0; i < n; ++i) {
        output[i] = 0;
    }

    for (int phase = 0; phase < stride && phase < n; ++phase) {
        int lane_sum = 0;
        for (int idx = phase; idx < n; idx += stride) {
            const int *src_ptr = input + idx;
            if (*src_ptr <= 0) {
                continue;
            }

            lane_sum += *src_ptr;
            if (lane_sum > clamp_limit) {
                lane_sum = clamp_limit;
            }

            *(output + idx) = lane_sum;
            reduced_sum += *src_ptr;
        }
    }

    return reduced_sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int strided_positive_prefix_sum(const int *input, int n, int stride, int clamp, int *output)
{
    if (input == 0 || output == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int clamp_limit = clamp < 0 ? 0 : clamp;

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(n - i));
        vint32m4_t vz = __riscv_vmv_v_x_i32m4(0, vl);
        __riscv_vse32_v_i32m4((int32_t *)(output + i), vz, vl);
        i += (int)vl;
    }

    const int lanes = (stride < n) ? stride : n;
    const size_t vlmax = __riscv_vsetvlmax_e32m4();
    vint32m4_t vsum_acc = __riscv_vmv_v_x_i32m4(0, vlmax);

    for (int lane_off = 0; lane_off < lanes; ) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(lanes - lane_off));
        vuint32m4_t vid = __riscv_vid_v_u32m4(vl);
        vuint32m4_t vlane = __riscv_vadd_vx_u32m4(vid, (uint32_t)lane_off, vl);

        vint32m4_t vlsum = __riscv_vmv_v_x_i32m4(0, vl);

        for (int base = 0; base < n; base += stride) {
            int row_len = n - base;
            if (row_len > stride) {
                row_len = stride;
            }
            if (row_len <= lane_off) {
                break;
            }

            vbool8_t minb = __riscv_vmsltu_vx_u32m4_b8(vlane, (uint32_t)row_len, vl);
            vint32m4_t vin_raw = __riscv_vle32_v_i32m4_m(minb, (const int32_t *)(input + base + lane_off), vl);
            vint32m4_t vzero = __riscv_vmv_v_x_i32m4(0, vl);
            vint32m4_t vin = __riscv_vmerge_vvm_i32m4(vzero, vin_raw, minb, vl);

            vbool8_t mpos = __riscv_vmsgt_vx_i32m4_b8(vin, 0, vl);
            mpos = __riscv_vmand_mm_b8(mpos, minb, vl);

            vsum_acc = __riscv_vadd_vv_i32m4_m(mpos, vsum_acc, vin, vl);
            vlsum = __riscv_vadd_vv_i32m4_m(mpos, vlsum, vin, vl);

            vbool8_t mclamp = __riscv_vmsgt_vx_i32m4_b8(vlsum, clamp_limit, vl);
            vint32m4_t vclamp = __riscv_vmv_v_x_i32m4(clamp_limit, vl);
            vlsum = __riscv_vmerge_vvm_i32m4(vlsum, vclamp, mclamp, vl);

            __riscv_vse32_v_i32m4_m(mpos, (int32_t *)(output + base + lane_off), vlsum, vl);
        }

        lane_off += (int)vl;
    }

    vint32m1_t vzero1 = __riscv_vmv_v_x_i32m1(0, 1);
    vint32m1_t vred = __riscv_vredsum_vs_i32m4_i32m1(vsum_acc, vzero1, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}

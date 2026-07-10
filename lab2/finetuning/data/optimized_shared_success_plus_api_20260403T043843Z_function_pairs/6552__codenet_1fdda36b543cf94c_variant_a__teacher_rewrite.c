/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6552
 * Dataset record id: teacher::codenet_1fdda36b543cf94c_variant_a::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_1fdda36b543cf94c_variant_a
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
int accumulate_threshold_prefix(const int *src, int length, int stride, int bias, int *prefix_out) {
    if (!src || !prefix_out || length <= 0 || stride <= 0) {
        return -1;
    }

    int running_sum = 0;
    int selected_count = 0;

    for (int i = 0; i < length; ++i) {
        int value = src[i * stride] - bias;
        if (value > 0) {
            running_sum += value;
            selected_count += 1;
        } else {
            running_sum += value / 2;
        }
        prefix_out[i] = running_sum;
    }

    for (int i = 1; i < length; ++i) {
        if (prefix_out[i] < prefix_out[i - 1]) {
            prefix_out[i] = prefix_out[i - 1];
        }
    }

    return selected_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_threshold_prefix(const int *src, int length, int stride, int bias, int *prefix_out)
{
    if (!src || !prefix_out || length <= 0 || stride <= 0) {
        return -1;
    }

    int running_sum = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)length);
    vuint32m1_t vpos_count = __riscv_vmv_v_x_u32m1(0, vlmax);

    for (int i = 0; i < length; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(length - i));
        vint32m1_t vs = __riscv_vlse32_v_i32m1(src + i * stride, byte_stride, vl);
        vint32m1_t vbiased = __riscv_vsub_vx_i32m1(vs, bias, vl);
        vbool32_t vpos = __riscv_vmsgt_vx_i32m1_b32(vbiased, 0, vl);
        vpos_count = __riscv_vadd_vx_u32m1_m(vpos, vpos_count, 1u, vl);

        vint32m1_t vhalf = __riscv_vsra_vx_i32m1(vbiased, 1, vl);
        vbool32_t vneg = __riscv_vmslt_vx_i32m1_b32(vbiased, 0, vl);
        vint32m1_t voddv = __riscv_vand_vx_i32m1(vbiased, 1, vl);
        vbool32_t vodd = __riscv_vmsne_vx_i32m1_b32(voddv, 0, vl);
        vbool32_t vnegodd = __riscv_vmand_mm_b32(vneg, vodd, vl);
        vhalf = __riscv_vadd_vx_i32m1_m(vnegodd, vhalf, 1, vl);

        vint32m1_t vcontrib = __riscv_vmerge_vvm_i32m1(vhalf, vbiased, vpos, vl);

        vint32m1_t vscan = vcontrib;
        for (size_t k = 1; k < vl; ++k) {
            vint32m1_t vshift = __riscv_vslide1up_vx_i32m1(vscan, 0, vl);
            vscan = __riscv_vadd_vv_i32m1(vscan, vshift, vl);
        }

        vscan = __riscv_vadd_vx_i32m1(vscan, running_sum, vl);
        __riscv_vse32_v_i32m1(prefix_out + i, vscan, vl);
        vint32m1_t vlast = __riscv_vslidedown_vx_i32m1(vscan, vl - 1, vl);
        running_sum = __riscv_vmv_x_s_i32m1_i32(vlast);

        i += (int)vl;
    }

    vuint32m1_t vzero_u32 = __riscv_vmv_v_x_u32m1(0, vlmax);
    vuint32m1_t vsum_u32 = __riscv_vredsum_vs_u32m1_u32m1(vpos_count, vzero_u32, vlmax);
    int selected_count = (int)__riscv_vmv_x_s_u32m1_u32(vsum_u32);

    int current_max = INT32_MIN;
    for (int i = 0; i < length; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(length - i));
        vint32m1_t v = __riscv_vle32_v_i32m1(prefix_out + i, vl);
        v = __riscv_vmax_vx_i32m1(v, current_max, vl);
        for (size_t k = 1; k < vl; ++k) {
            vint32m1_t vshift = __riscv_vslide1up_vx_i32m1(v, INT32_MIN, vl);
            v = __riscv_vmax_vv_i32m1(v, vshift, vl);
        }
        __riscv_vse32_v_i32m1(prefix_out + i, v, vl);
        vint32m1_t vlast = __riscv_vslidedown_vx_i32m1(v, vl - 1, vl);
        current_max = __riscv_vmv_x_s_i32m1_i32(vlast);
        i += (int)vl;
    }

    return selected_count;
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3427
 * Dataset record id: teacher::codenet_8210639acc61daa0_variant_a::grounded_direct_v1
 * sample_id: codenet_8210639acc61daa0_variant_a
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
int find_and_reduce_matching_blocks(const int *data, int block_count, int stride, int width, int ref_block, int reduce_step, int *reduction_out) {
    if (!data || !reduction_out || block_count <= 0 || width <= 0 || stride < width ||
        ref_block < 0 || ref_block >= block_count || reduce_step <= 0) {
        return 0;
    }

    int matches = 0;
    int total = 0;
    int ref_base = ref_block * stride;

    for (int i = 0; i < block_count; ++i) {
        int base = i * stride;
        int equal = 0;

        if (data[base] == data[ref_base]) {
            equal = 1;
            for (int j = 1; j < width; ++j) {
                if (data[base + j] != data[ref_base + j]) {
                    equal = 0;
                    break;
                }
            }
        }

        if (equal) {
            ++matches;
            for (int j = 0; j < width; j += reduce_step) {
                total += data[base + j];
            }
        } else {
            for (int j = 0; j < width; j += reduce_step) {
                if (data[base + j] > data[ref_base + j]) {
                    total -= (data[base + j] - data[ref_base + j]);
                }
            }
        }
    }

    *reduction_out = total;
    return matches;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_and_reduce_matching_blocks(const int *data, int block_count, int stride, int width, int ref_block, int reduce_step, int *reduction_out)
{
    if (!data || !reduction_out || block_count <= 0 || width <= 0 || stride < width ||
        ref_block < 0 || ref_block >= block_count || reduce_step <= 0) {
        return 0;
    }

    const int32_t *data32 = (const int32_t *)data;
    int matches = 0;
    int ref_base = ref_block * stride;
    int reduce_count = (width + reduce_step - 1) / reduce_step;
    ptrdiff_t reduce_byte_stride = (ptrdiff_t)reduce_step * (ptrdiff_t)sizeof(int32_t);
    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    size_t reduce_u = (size_t)reduce_count;
    size_t full = reduce_u / vlmax;
    size_t rem = reduce_u - full * vlmax;
    vbool32_t mrem = __riscv_vmsltu_vx_u32m1_b32(vid, rem, vlmax);

    vint32m1_t vtotal = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < block_count; ++i) {
        int base = i * stride;
        int equal = 0;
        if (data32[base] == data32[ref_base]) {
            equal = 1;
            for (int j = 1; j < width; ++j) {
                if (data32[base + j] != data32[ref_base + j]) {
                    equal = 0;
                    break;
                }
            }
        }

        if (equal) {
            ++matches;
            size_t k = 0;
            for (size_t chunk = 0; chunk < full; ++chunk) {
                vint32m1_t vs = __riscv_vlse32_v_i32m1(
                    data32 + base + (ptrdiff_t)k * (ptrdiff_t)reduce_step, reduce_byte_stride, vlmax);
                vtotal = __riscv_vadd_vv_i32m1(vtotal, vs, vlmax);
                k += vlmax;
            }
            if (rem) {
                vint32m1_t vs = __riscv_vlse32_v_i32m1_m(
                    mrem, data32 + base + (ptrdiff_t)k * (ptrdiff_t)reduce_step, reduce_byte_stride, vlmax);
                vtotal = __riscv_vadd_vv_i32m1_m(mrem, vtotal, vs, vlmax);
            }
        } else {
            size_t k = 0;
            for (size_t chunk = 0; chunk < full; ++chunk) {
                vint32m1_t vblk = __riscv_vlse32_v_i32m1(
                    data32 + base + (ptrdiff_t)k * (ptrdiff_t)reduce_step, reduce_byte_stride, vlmax);
                vint32m1_t vref = __riscv_vlse32_v_i32m1(
                    data32 + ref_base + (ptrdiff_t)k * (ptrdiff_t)reduce_step, reduce_byte_stride, vlmax);
                vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vref, vblk, vlmax);
                vbool32_t m = __riscv_vmsgt_vv_i32m1_b32(vblk, vref, vlmax);
                vtotal = __riscv_vadd_vv_i32m1_m(m, vtotal, vdiff, vlmax);
                k += vlmax;
            }
            if (rem) {
                vint32m1_t vblk = __riscv_vlse32_v_i32m1_m(
                    mrem, data32 + base + (ptrdiff_t)k * (ptrdiff_t)reduce_step, reduce_byte_stride, vlmax);
                vint32m1_t vref = __riscv_vlse32_v_i32m1_m(
                    mrem, data32 + ref_base + (ptrdiff_t)k * (ptrdiff_t)reduce_step, reduce_byte_stride, vlmax);
                vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vref, vblk, vlmax);
                vbool32_t mgt = __riscv_vmsgt_vv_i32m1_b32(vblk, vref, vlmax);
                vbool32_t m = __riscv_vmand_mm_b32(mrem, mgt, vlmax);
                vtotal = __riscv_vadd_vv_i32m1_m(m, vtotal, vdiff, vlmax);
            }
        }
    }

    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vtotal, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
    *reduction_out = __riscv_vmv_x_s_i32m1_i32(vred);
    return matches;
}

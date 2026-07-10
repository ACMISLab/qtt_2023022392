/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1784
 * Dataset record id: teacher::codenet_400b0a6f52b0acb3_variant_a::grounded_direct_v1
 * sample_id: codenet_400b0a6f52b0acb3_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: mat2d_int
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
int rebalance_strided_segments(const int *limits, int rows, int width, int stride, int *values, int *row_accum) {
    if (!limits || !values || !row_accum || rows <= 0 || width <= 0) {
        return 0;
    }

    int total = 0;
    int state = 3;

    for (int r = 0; r < rows; ++r) {
        int cap = limits[r];
        if (cap < 0) cap = 0;
        if (cap > width) cap = width;

        int row_sum = 0;
        int base = r * width;

        for (int j = 0; j < cap; ++j) {
            int col = (j * stride + r) % width;
            if (col < 0) col += width;

            int idx = base + col;
            int delta = (state % 13) - 6;
            int cur = values[idx];

            if (cur < delta) {
                cur += delta * 2;
            } else if (((j + r) & 1) == 0) {
                cur -= delta;
            } else {
                cur = cur + delta - (cur >> 2);
            }

            values[idx] = cur;
            row_sum += cur;
            state += 2;
        }

        row_accum[r] = row_sum;
        total += row_sum;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int rebalance_strided_segments(const int *limits, int rows, int width, int stride, int *values, int *row_accum)
{
    if (!limits || !values || !row_accum || rows <= 0 || width <= 0) {
        return 0;
    }

    int total = 0;
    int state = 3;

    for (int r = 0; r < rows; ++r) {
        int cap = limits[r];
        if (cap < 0) cap = 0;
        if (cap > width) cap = width;

        int base = r * width;
        if (cap == 0) {
            row_accum[r] = 0;
            continue;
        }

        if (stride == 0) {
            int row_sum = 0;
            int col = r % width;
            if (col < 0) col += width;
            int idx = base + col;
            for (int j = 0; j < cap; ++j) {
                int delta = (state % 13) - 6;
                int cur = values[idx];

                if (cur < delta) {
                    cur += delta * 2;
                } else if (((j + r) & 1) == 0) {
                    cur -= delta;
                } else {
                    cur = cur + delta - (cur >> 2);
                }

                values[idx] = cur;
                row_sum += cur;
                state += 2;
            }

            row_accum[r] = row_sum;
            total += row_sum;
            continue;
        }

        size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
        vuint32m1_t vidmax = __riscv_vid_v_u32m1(vlmax);
        vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

        int j = 0;
        while (j < cap) {
            int col = (j * stride + r) % width;
            if (col < 0) col += width;

            int remain = cap - j;
            int run = 1;
            if (stride > 0) {
                run = 1 + (width - 1 - col) / stride;
            } else {
                run = 1 + col / (-stride);
            }
            if (run > remain) run = remain;

            size_t vl = __riscv_vsetvl_e32m1((size_t)run);
            run = (int)vl;

            int *base_ptr = values + base + col;
            ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
            vint32m1_t vcur = __riscv_vlse32_v_i32m1(base_ptr, byte_stride, vl);

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t vstate = __riscv_vadd_vx_u32m1(__riscv_vmul_vx_u32m1(vid, 2, vl), (uint32_t)state, vl);
            vuint32m1_t vmod = __riscv_vremu_vx_u32m1(vstate, 13, vl);
            vuint32m1_t vdelta_u = __riscv_vsub_vx_u32m1(vmod, 6, vl);
            vint32m1_t vdelta = __riscv_vreinterpret_v_u32m1_i32m1(vdelta_u);

            vbool32_t mask_lt = __riscv_vmslt_vv_i32m1_b32(vcur, vdelta, vl);
            uint32_t base_parity = (uint32_t)((j + r) & 1);
            vuint32m1_t vpar = __riscv_vand_vx_u32m1(vid, 1, vl);
            vbool32_t mask_even = __riscv_vmseq_vx_u32m1_b32(vpar, base_parity, vl);
            vbool32_t mask_case2 = __riscv_vmand_mm_b32(__riscv_vmnot_m_b32(mask_lt, vl), mask_even, vl);

            vint32m1_t res1 = __riscv_vadd_vv_i32m1(vcur, __riscv_vmul_vx_i32m1(vdelta, 2, vl), vl);
            vint32m1_t res2 = __riscv_vsub_vv_i32m1(vcur, vdelta, vl);
            vint32m1_t shifted = __riscv_vsra_vx_i32m1(vcur, 2, vl);
            vint32m1_t res3 = __riscv_vadd_vv_i32m1(__riscv_vsub_vv_i32m1(vcur, shifted, vl), vdelta, vl);

            vint32m1_t vout = __riscv_vmerge_vvm_i32m1(res3, res2, mask_case2, vl);
            vout = __riscv_vmerge_vvm_i32m1(vout, res1, mask_lt, vl);

            __riscv_vsse32_v_i32m1(base_ptr, byte_stride, vout, vl);

            vbool32_t mask_run = __riscv_vmsltu_vx_u32m1_b32(vidmax, (uint32_t)run, vlmax);
            vsum = __riscv_vadd_vv_i32m1_m(mask_run, vsum, vout, vlmax);

            state += 2 * run;
            j += run;
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
        int32_t row_sum32 = 0;
        __riscv_vse32_v_i32m1(&row_sum32, vred, 1);
        int row_sum = (int)row_sum32;

        row_accum[r] = row_sum;
        total += row_sum;
    }

    return total;
}

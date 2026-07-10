/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4268
 * Dataset record id: teacher::codenet_a41f188eddd31e60_variant_a::grounded_direct_v1
 * sample_id: codenet_a41f188eddd31e60_variant_a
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
int max_stride_segment_sum(const int *seq, int n, int stride, int reset_cutoff) {
    if (!seq || n <= 0 || stride <= 0) {
        return 0;
    }

    int best = seq[0];

    for (int offset = 0; offset < stride && offset < n; ++offset) {
        int running = 0;

        for (int idx = offset; idx < n; idx += stride) {
            int v = seq[idx];

            if (v <= reset_cutoff) {
                if (v > best) {
                    best = v;
                }
                running = 0;
                continue;
            }

            running += v;

            if (running > best) {
                best = running;
            }

            if (running < 0) {
                running = 0;
            }
        }
    }

    return best;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int max_stride_segment_sum(const int *seq, int n, int stride, int reset_cutoff)
{
    if (!seq || n <= 0 || stride <= 0) {
        return 0;
    }

    int best_scalar = seq[0];
    const int lane_count = (stride < n) ? stride : n;
    const int int_min = (-2147483647 - 1);

    int offset_base = 0;
    while (offset_base < lane_count) {
        const size_t vl_block = __riscv_vsetvl_e32m1((size_t)(lane_count - offset_base));
        vint32m1_t vbest = __riscv_vmv_v_x_i32m1(int_min, vl_block);
        vint32m1_t running = __riscv_vmv_v_x_i32m1(0, vl_block);
        const vint32m1_t vzero_full = __riscv_vmv_v_x_i32m1(0, vl_block);

        for (int idx_base = offset_base; idx_base < n; idx_base += stride) {
            const int row_start = idx_base - offset_base;
            int row_valid = n - row_start;
            if (row_valid > stride) {
                row_valid = stride;
            }

            int valid = row_valid - offset_base;
            if (valid <= 0) {
                break;
            }
            if ((size_t)valid > vl_block) {
                valid = (int)vl_block;
            }

            const size_t vl = __riscv_vsetvl_e32m1((size_t)valid);
            const vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(seq + idx_base), vl);

            vbest = __riscv_vmax_vv_i32m1_tu(vbest, vbest, v, vl);

            const vbool32_t mreset = __riscv_vmsle_vx_i32m1_b32(v, reset_cutoff, vl);
            const vbool32_t mkeep = __riscv_vmsgt_vx_i32m1_b32(v, reset_cutoff, vl);

            const vint32m1_t running_added = __riscv_vadd_vv_i32m1_tu(running, running, v, vl);
            const vint32m1_t running_new =
                __riscv_vmerge_vvm_i32m1_tu(running_added, running_added, vzero_full, mreset, vl);

            const vint32m1_t best_run = __riscv_vmax_vv_i32m1_tu(vbest, vbest, running_new, vl);
            vbest = __riscv_vmerge_vvm_i32m1_tu(vbest, vbest, best_run, mkeep, vl);

            const vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(running_new, 0, vl);
            running = __riscv_vmerge_vvm_i32m1_tu(running_new, running_new, vzero_full, mneg, vl);
        }

        __riscv_vsetvl_e32m1(vl_block);
        const vint32m1_t init = __riscv_vmv_v_x_i32m1(int_min, vl_block);
        const vint32m1_t red = __riscv_vredmax_vs_i32m1_i32m1(vbest, init, vl_block);
        const int block_best = __riscv_vmv_x_s_i32m1_i32(red);
        if (block_best > best_scalar) {
            best_scalar = block_best;
        }

        offset_base += (int)vl_block;
    }

    return best_scalar;
}

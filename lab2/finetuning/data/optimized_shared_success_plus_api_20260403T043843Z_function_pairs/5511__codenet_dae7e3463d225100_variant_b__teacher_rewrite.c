/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5511
 * Dataset record id: teacher::codenet_dae7e3463d225100_variant_b::grounded_direct_v1
 * sample_id: codenet_dae7e3463d225100_variant_b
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
void blockwise_peak_prune(const int *matrix, int rows, int cols, int stride, int block_h, int block_w, unsigned char *keep, int keep_stride)
{
    if (!matrix || !keep || rows <= 0 || cols <= 0 || stride < cols || keep_stride < cols || block_h <= 0 || block_w <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        unsigned char *krow = keep + r * keep_stride;
        for (int c = 0; c < cols; ++c) {
            krow[c] = 1u;
        }
    }

    for (int br = 0; br < rows; br += block_h) {
        int r_end = br + block_h;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block_w) {
            int c_end = bc + block_w;
            if (c_end > cols) {
                c_end = cols;
            }

            int best_r = br;
            int best_c = bc;
            int best_value = matrix[br * stride + bc];

            for (int r = br; r < r_end; ++r) {
                const int *mrow = matrix + r * stride;
                for (int c = bc; c < c_end; ++c) {
                    if (mrow[c] > best_value) {
                        best_value = mrow[c];
                        best_r = r;
                        best_c = c;
                    }
                }
            }

            for (int r = br; r < r_end; ++r) {
                unsigned char *krow = keep + r * keep_stride;
                for (int c = bc; c < c_end; ++c) {
                    if (r != best_r || c != best_c) {
                        krow[c] = 0u;
                    }
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void blockwise_peak_prune(const int *matrix, int rows, int cols, int stride, int block_h, int block_w, unsigned char *keep, int keep_stride)
{
    if (!matrix || !keep || rows <= 0 || cols <= 0 || stride < cols || keep_stride < cols || block_h <= 0 || block_w <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        unsigned char *krow = keep + r * keep_stride;
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e8m1((size_t)(cols - c));
            vuint8m1_t vz = __riscv_vmv_v_x_u8m1(0, vl);
            __riscv_vse8_v_u8m1(krow + c, vz, vl);
            c += (int)vl;
        }
    }

    for (int br = 0; br < rows; br += block_h) {
        int r_end = br + block_h;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block_w) {
            int c_end = bc + block_w;
            if (c_end > cols) {
                c_end = cols;
            }

            const int width = c_end - bc;
            const size_t vlmax = __riscv_vsetvl_e32m1((size_t)width);
            const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);

            const int init_value = matrix[br * stride + bc];
            const uint32_t init_index = (uint32_t)(br * stride + bc);
            const int64_t init_key = ((int64_t)init_value << 32) | (int64_t)(uint32_t)(~init_index);
            vint64m2_t vbest = __riscv_vmv_v_x_i64m2(init_key, vlmax);

            for (int r = br; r < r_end; ++r) {
                const int *mrow = matrix + r * stride;
                int c = bc;
                while (c < c_end) {
                    const size_t vl = __riscv_vsetvl_e32m1((size_t)(c_end - c));

                    const vint32m1_t v = __riscv_vle32_v_i32m1(mrow + c, vl);
                    const vint64m2_t v64 = __riscv_vsext_vf2_i64m2(v, vl);
                    vuint64m2_t key_hi = __riscv_vreinterpret_v_i64m2_u64m2(v64);
                    key_hi = __riscv_vsll_vx_u64m2(key_hi, 32, vl);

                    const uint32_t base = (uint32_t)(r * stride + c);
                    const vuint32m1_t idx = __riscv_vadd_vx_u32m1(vid, base, vl);
                    const vuint32m1_t tie = __riscv_vxor_vx_u32m1(idx, 0xFFFFFFFFu, vl);

                    const vuint64m2_t key_lo = __riscv_vwaddu_vx_u64m2(tie, 0, vl);
                    const vuint64m2_t key_u64 = __riscv_vor_vv_u64m2(key_hi, key_lo, vl);
                    const vint64m2_t key = __riscv_vreinterpret_v_u64m2_i64m2(key_u64);

                    const vbool32_t m = __riscv_vmslt_vv_i64m2_b32(vbest, key, vl);
                    vbest = __riscv_vmerge_vvm_i64m2(vbest, key, m, vl);
                    c += (int)vl;
                }
            }

            const vint64m1_t vred_init = __riscv_vmv_v_x_i64m1(init_key, 1);
            const vint64m1_t vred = __riscv_vredmax_vs_i64m2_i64m1(vbest, vred_init, vlmax);
            const int64_t best_key = __riscv_vmv_x_s_i64m1_i64(vred);
            const uint32_t best_index = ~((uint32_t)best_key);
            const int best_r = (int)(best_index / (uint32_t)stride);
            const int best_c = (int)(best_index - (uint32_t)best_r * (uint32_t)stride);
            keep[best_r * keep_stride + best_c] = 1u;
        }
    }
}

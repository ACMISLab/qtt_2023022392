/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5408
 * Dataset record id: teacher::codenet_d715df57b9cbf8d0_variant_b::grounded_direct_v1
 * sample_id: codenet_d715df57b9cbf8d0_variant_b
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
int block_mode_pooling(const int *src, int rows, int cols, int block_h, int block_w, int *dst_modes, int *dst_strength) {
    if (!src || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return 0;
    }

    int out_idx = 0;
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

            int best_val = src[br * cols + bc];
            int best_cnt = -1;

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    int candidate = src[r * cols + c];
                    int cnt = 0;

                    for (int rr = br; rr < r_end; ++rr) {
                        for (int cc = bc; cc < c_end; ++cc) {
                            if (src[rr * cols + cc] == candidate) {
                                ++cnt;
                            }
                        }
                    }

                    if (cnt > best_cnt || (cnt == best_cnt && candidate < best_val)) {
                        best_cnt = cnt;
                        best_val = candidate;
                    }
                }
            }

            if (dst_modes) {
                dst_modes[out_idx] = best_val;
            }
            if (dst_strength) {
                dst_strength[out_idx] = best_cnt;
            }
            ++out_idx;
        }
    }

    return out_idx;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int block_mode_pooling(const int *src, int rows, int cols, int block_h, int block_w, int *dst_modes, int *dst_strength)
{
    if (!src || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    int out_idx = 0;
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

            int best_val = src[br * cols + bc];
            int best_cnt = -1;
            int block_cols = c_end - bc;

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    int candidate = src[r * cols + c];
                    vint32m1_t vacc = vzero;

                    for (int rr = br; rr < r_end; ++rr) {
                        const int32_t *row_ptr = (const int32_t *)(src + rr * cols + bc);
                        int offset = 0;
                        while (offset < block_cols) {
                            size_t vl = __riscv_vsetvl_e32m1((size_t)(block_cols - offset));
                            vint32m1_t v = __riscv_vle32_v_i32m1(row_ptr + offset, vl);
                            vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(v, candidate, vl);
                            vacc = __riscv_vadd_vx_i32m1_m(meq, vacc, 1, vl);
                            offset += (int)vl;
                        }
                    }

                    __riscv_vsetvl_e32m1(vlmax);
                    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
                    int cnt = __riscv_vmv_x_s_i32m1_i32(vred);

                    if (cnt > best_cnt || (cnt == best_cnt && candidate < best_val)) {
                        best_cnt = cnt;
                        best_val = candidate;
                    }
                }
            }

            if (dst_modes) {
                dst_modes[out_idx] = best_val;
            }
            if (dst_strength) {
                dst_strength[out_idx] = best_cnt;
            }
            ++out_idx;
        }
    }

    return out_idx;
}

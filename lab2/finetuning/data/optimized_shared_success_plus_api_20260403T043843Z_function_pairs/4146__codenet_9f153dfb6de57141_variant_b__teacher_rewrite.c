/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4146
 * Dataset record id: teacher::codenet_9f153dfb6de57141_variant_b::grounded_direct_v1
 * sample_id: codenet_9f153dfb6de57141_variant_b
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
int block_mode_map_1to100(const int *matrix, int rows, int cols, int block_h, int block_w, int *mode_out) {
    if (!matrix || !mode_out || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return 0;
    }

    int out_rows = (rows + block_h - 1) / block_h;
    int out_cols = (cols + block_w - 1) / block_w;
    int out_index = 0;

    for (int br = 0; br < rows; br += block_h) {
        for (int bc = 0; bc < cols; bc += block_w) {
            int freq[101] = {0};

            int r_end = br + block_h;
            if (r_end > rows) r_end = rows;
            int c_end = bc + block_w;
            if (c_end > cols) c_end = cols;

            for (int r = br; r < r_end; ++r) {
                const int *row_ptr = matrix + r * cols;
                for (int c = bc; c < c_end; ++c) {
                    int v = row_ptr[c];
                    if (v >= 1 && v <= 100) {
                        freq[v] += 1;
                    }
                }
            }

            int best_value = 0;
            int best_count = 0;
            for (int v = 1; v <= 100; ++v) {
                if (freq[v] > best_count) {
                    best_count = freq[v];
                    best_value = v;
                }
            }

            mode_out[out_index++] = best_value;
        }
    }

    return out_rows * out_cols;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int block_mode_map_1to100(const int *matrix, int rows, int cols, int block_h, int block_w, int *mode_out)
{
    if (!matrix || !mode_out || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return 0;
    }

    int out_rows = (rows + block_h - 1) / block_h;
    int out_cols = (cols + block_w - 1) / block_w;
    int out_index = 0;

    for (int br = 0; br < rows; br += block_h) {
        for (int bc = 0; bc < cols; bc += block_w) {
            int freq[101];
            for (int i = 0; i <= 100; ++i) {
                freq[i] = 0;
            }

            int r_end = br + block_h;
            if (r_end > rows) r_end = rows;
            int c_end = bc + block_w;
            if (c_end > cols) c_end = cols;

            for (int r = br; r < r_end; ++r) {
                const int *row_ptr = matrix + r * cols;
                int c = bc;
                while (c < c_end) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(c_end - c));
                    vint32m1_t vvals = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + c), vl);

                    for (int val = 1; val <= 100; ++val) {
                        vbool32_t is_eq = __riscv_vmseq_vx_i32m1_b32(vvals, val, vl);
                        freq[val] += (int)__riscv_vcpop_m_b32(is_eq, vl);
                    }
                    c += (int)vl;
                }
            }

            int best_value = 0;
            int best_count = 0;
            for (int v = 1; v <= 100; ++v) {
                if (freq[v] > best_count) {
                    best_count = freq[v];
                    best_value = v;
                }
            }

            mode_out[out_index++] = best_value;
        }
    }

    return out_rows * out_cols;
}

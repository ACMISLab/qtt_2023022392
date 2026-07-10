/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6630
 * Dataset record id: teacher::codenet_0a164893de752fd1_variant_b::grounded_direct_v1
 * sample_id: codenet_0a164893de752fd1_variant_b
 * split: val
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
 * profile_bucket: mat2d_fp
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
int find_energy_tile(const float *matrix, int rows, int cols, int tile_h, int tile_w, float threshold, int *out_tile_row, int *out_tile_col)
{
    if (matrix == 0 || rows <= 0 || cols <= 0 || tile_h <= 0 || tile_w <= 0) {
        return -1;
    }

    int tile_rows = rows - tile_h + 1;
    int tile_cols = cols - tile_w + 1;
    if (tile_rows <= 0 || tile_cols <= 0) {
        return -1;
    }

    int total_tiles = tile_rows * tile_cols;
    if (threshold <= 0.0f) {
        if (out_tile_row) {
            *out_tile_row = 0;
        }
        if (out_tile_col) {
            *out_tile_col = 0;
        }
        return 0;
    }

    int step = 1;
    while (step <= total_tiles / 2) {
        step <<= 1;
    }

    int passed = -1;
    while (step > 0) {
        int probe = passed + step;
        if (probe < total_tiles) {
            float prefix_energy = 0.0f;
            int t = 0;
            while (t <= probe) {
                int tr = t / tile_cols;
                int tc = t % tile_cols;

                int r = 0;
                while (r < tile_h) {
                    int c = 0;
                    int base = (tr + r) * cols + tc;
                    while (c < tile_w) {
                        float v = matrix[base + c];
                        prefix_energy += v * v;
                        c++;
                    }
                    r++;
                }

                t++;
            }

            if (prefix_energy < threshold) {
                passed = probe;
            }
        }
        step >>= 1;
    }

    int answer = passed + 1;
    if (answer >= total_tiles) {
        return -1;
    }

    if (out_tile_row) {
        *out_tile_row = answer / tile_cols;
    }
    if (out_tile_col) {
        *out_tile_col = answer % tile_cols;
    }

    return answer;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_energy_tile(const float *matrix, int rows, int cols, int tile_h, int tile_w, float threshold, int *out_tile_row, int *out_tile_col)
{
    if (matrix == 0 || rows <= 0 || cols <= 0 || tile_h <= 0 || tile_w <= 0) {
        return -1;
    }

    int tile_rows = rows - tile_h + 1;
    int tile_cols = cols - tile_w + 1;
    if (tile_rows <= 0 || tile_cols <= 0) {
        return -1;
    }

    int total_tiles = tile_rows * tile_cols;
    if (threshold <= 0.0f) {
        if (out_tile_row) {
            *out_tile_row = 0;
        }
        if (out_tile_col) {
            *out_tile_col = 0;
        }
        return 0;
    }

    int step = 1;
    while (step <= total_tiles / 2) {
        step <<= 1;
    }

    int passed = -1;
    while (step > 0) {
        int probe = passed + step;
        if (probe < total_tiles) {
            float prefix_energy = 0.0f;
            int t = 0;
            while (t <= probe) {
                int tr = t / tile_cols;
                int tc = t % tile_cols;

                int r = 0;
                while (r < tile_h) {
                    int base = (tr + r) * cols + tc;
                    const float *rowp = matrix + base;
                    size_t vl = __riscv_vsetvl_e32m1((size_t)tile_w);
                    vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(0.0f, vl);
                    int c = 0;
                    int remaining = tile_w;
                    while (remaining >= (int)vl) {
                        vfloat32m1_t vv = __riscv_vle32_v_f32m1(rowp + c, vl);
                        vacc = __riscv_vfmacc_vv_f32m1(vacc, vv, vv, vl);
                        c += (int)vl;
                        remaining -= (int)vl;
                    }

                    float tail_sum = 0.0f;
                    while (remaining > 0) {
                        float v = rowp[c];
                        tail_sum += v * v;
                        c++;
                        remaining--;
                    }

                    vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
                    vfloat32m1_t vrow_sum = __riscv_vfredusum_vs_f32m1_f32m1(vacc, vzero, vl);
                    prefix_energy += __riscv_vfmv_f_s_f32m1_f32(vrow_sum) + tail_sum;
                    r++;
                }

                t++;
            }

            if (prefix_energy < threshold) {
                passed = probe;
            }
        }
        step >>= 1;
    }

    int answer = passed + 1;
    if (answer >= total_tiles) {
        return -1;
    }

    if (out_tile_row) {
        *out_tile_row = answer / tile_cols;
    }
    if (out_tile_col) {
        *out_tile_col = answer % tile_cols;
    }

    return answer;
}

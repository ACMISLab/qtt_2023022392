/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6764
 * Dataset record id: teacher::codenet_42f618d4b73c3a45_variant_b::grounded_direct_v1
 * sample_id: codenet_42f618d4b73c3a45_variant_b
 * split: val
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
void build_amida_heatmap(int w, int n, const int amida[][2], const float *field, int field_rows, int field_cols, float *heatmap, int heatmap_stride) {
    if (w <= 0 || n < 0 || field_rows <= 0 || field_cols <= 0 || heatmap_stride < w) {
        return;
    }

    for (int r = 0; r < w; ++r) {
        for (int c = 0; c < w; ++c) {
            heatmap[r * heatmap_stride + c] = 0.0f;
        }
    }

    for (int start = 0; start < w; ++start) {
        int current_pos = start;

        for (int idx = 0; idx < n; ++idx) {
            int next_pos = current_pos;
            int left = amida[idx][0];
            int right = amida[idx][1];

            if (left >= 0 && left < w && right >= 0 && right < w && left != right) {
                if (current_pos == left) {
                    next_pos = right;
                } else if (current_pos == right) {
                    next_pos = left;
                }
            }

            int row = idx % field_rows;
            int col = next_pos % field_cols;

            float local = field[row * field_cols + col];
            if (row > 0) {
                local += 0.5f * field[(row - 1) * field_cols + col];
            }
            if (row + 1 < field_rows) {
                local += 0.5f * field[(row + 1) * field_cols + col];
            }
            if (col > 0) {
                local += 0.5f * field[row * field_cols + (col - 1)];
            }
            if (col + 1 < field_cols) {
                local += 0.5f * field[row * field_cols + (col + 1)];
            }

            heatmap[start * heatmap_stride + next_pos] += local;
            heatmap[start * heatmap_stride + current_pos] += 0.25f * local;
            current_pos = next_pos;
        }

        heatmap[start * heatmap_stride + current_pos] += 1.0f;
    }

    for (int r = 0; r < w; ++r) {
        float sum = 0.0f;
        for (int c = 0; c < w; ++c) {
            sum += heatmap[r * heatmap_stride + c];
        }
        if (sum > 0.0f) {
            float inv = 1.0f / sum;
            for (int c = 0; c < w; ++c) {
                heatmap[r * heatmap_stride + c] *= inv;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void build_amida_heatmap(int w, int n, const int amida[][2], const float *field, int field_rows, int field_cols, float *heatmap, int heatmap_stride)
{
    if (w <= 0 || n < 0 || field_rows <= 0 || field_cols <= 0 || heatmap_stride < w) {
        return;
    }

    for (int r = 0; r < w; ++r) {
        float *row_ptr = heatmap + r * heatmap_stride;
        int c = 0;
        while (c < w) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(w - c));
            __riscv_vse32_v_f32m1(row_ptr + c, __riscv_vfmv_v_f_f32m1(0.0f, vl), vl);
            c += (int)vl;
        }
    }

    for (int start = 0; start < w; ++start) {
        int current_pos = start;

        for (int idx = 0; idx < n; ++idx) {
            int next_pos = current_pos;
            int left = amida[idx][0];
            int right = amida[idx][1];

            if (left >= 0 && left < w && right >= 0 && right < w && left != right) {
                if (current_pos == left) {
                    next_pos = right;
                } else if (current_pos == right) {
                    next_pos = left;
                }
            }

            int row = idx % field_rows;
            int col = next_pos % field_cols;

            float local = field[row * field_cols + col];
            if (row > 0) {
                local += 0.5f * field[(row - 1) * field_cols + col];
            }
            if (row + 1 < field_rows) {
                local += 0.5f * field[(row + 1) * field_cols + col];
            }
            if (col > 0) {
                local += 0.5f * field[row * field_cols + (col - 1)];
            }
            if (col + 1 < field_cols) {
                local += 0.5f * field[row * field_cols + (col + 1)];
            }

            heatmap[start * heatmap_stride + next_pos] += local;
            heatmap[start * heatmap_stride + current_pos] += 0.25f * local;
            current_pos = next_pos;
        }

        heatmap[start * heatmap_stride + current_pos] += 1.0f;
    }

    for (int r = 0; r < w; ++r) {
        float *row_ptr = heatmap + r * heatmap_stride;
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)w);
        vfloat32m1_t vsum = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

        int c = 0;
        while (c < w) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(w - c));
            vfloat32m1_t v = __riscv_vle32_v_f32m1(row_ptr + c, vl);
            vsum = __riscv_vfadd_vv_f32m1(vsum, v, vl);
            c += (int)vl;
        }

        vfloat32m1_t red = __riscv_vfredusum_vs_f32m1_f32m1(vsum, __riscv_vfmv_v_f_f32m1(0.0f, vlmax), vlmax);
        float sum = __riscv_vfmv_f_s_f32m1_f32(red);
        if (sum > 0.0f) {
            float inv = 1.0f / sum;
            c = 0;
            while (c < w) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(w - c));
                vfloat32m1_t v = __riscv_vle32_v_f32m1(row_ptr + c, vl);
                v = __riscv_vfmul_vf_f32m1(v, inv, vl);
                __riscv_vse32_v_f32m1(row_ptr + c, v, vl);
                c += (int)vl;
            }
        }
    }
}

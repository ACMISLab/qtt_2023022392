/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4876
 * Dataset record id: teacher::codenet_bee80af514f620b9_variant_b::grounded_direct_v1
 * sample_id: codenet_bee80af514f620b9_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
int tiled_stencil_relaxation(const float *src, float *dst, int rows, int cols, int stride, int tile_h, int tile_w, float center_weight, float neighbor_weight) {
    int changed = 0;
    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols || tile_h <= 0 || tile_w <= 0) {
        return 0;
    }

    int block_row = 0;
    while (block_row < rows) {
        int block_end_row = block_row + tile_h;
        if (block_end_row > rows) {
            block_end_row = rows;
        }

        int block_col = 0;
        while (block_col < cols) {
            int block_end_col = block_col + tile_w;
            if (block_end_col > cols) {
                block_end_col = cols;
            }

            int i = block_row;
            while (i < block_end_row) {
                int j = block_col;
                while (j < block_end_col) {
                    int up = (i > 0) ? (i - 1) : i;
                    int down = (i + 1 < rows) ? (i + 1) : i;
                    int left = (j > 0) ? (j - 1) : j;
                    int right = (j + 1 < cols) ? (j + 1) : j;

                    float updated = src[i * stride + j] * center_weight;
                    updated += (src[up * stride + j] + src[down * stride + j] +
                                src[i * stride + left] + src[i * stride + right]) * neighbor_weight;
                    dst[i * stride + j] = updated;

                    float diff = updated - src[i * stride + j];
                    if (diff < 0.0f) {
                        diff = -diff;
                    }
                    if (diff > 0.0001f) {
                        changed++;
                    }
                    j++;
                }
                i++;
            }

            block_col = block_end_col;
        }

        block_row = block_end_row;
    }

    return changed;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int tiled_stencil_relaxation(const float *src, float *dst, int rows, int cols, int stride, int tile_h, int tile_w, float center_weight, float neighbor_weight)
{
    int changed = 0;
    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols || tile_h <= 0 || tile_w <= 0) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vuint32m1_t vchanged = __riscv_vmv_v_x_u32m1(0, vlmax);

    int block_row = 0;
    while (block_row < rows) {
        int block_end_row = block_row + tile_h;
        if (block_end_row > rows) {
            block_end_row = rows;
        }

        int block_col = 0;
        while (block_col < cols) {
            int block_end_col = block_col + tile_w;
            if (block_end_col > cols) {
                block_end_col = cols;
            }

            int i = block_row;
            while (i < block_end_row) {
                int up = (i > 0) ? (i - 1) : i;
                int down = (i + 1 < rows) ? (i + 1) : i;

                const float *row_c = src + (int64_t)i * stride;
                const float *row_u = src + (int64_t)up * stride;
                const float *row_d = src + (int64_t)down * stride;
                float *row_out = dst + (int64_t)i * stride;

                int vec_start = block_col;
                if (vec_start < 1) {
                    vec_start = 1;
                }
                int vec_end = block_end_col;
                if (vec_end > cols - 1) {
                    vec_end = cols - 1;
                }

                int j = block_col;
                while (j < vec_start) {
                    int left = (j > 0) ? (j - 1) : j;
                    int right = (j + 1 < cols) ? (j + 1) : j;

                    float updated = row_c[j] * center_weight;
                    updated += (row_u[j] + row_d[j] + row_c[left] + row_c[right]) * neighbor_weight;
                    row_out[j] = updated;

                    float diff = updated - row_c[j];
                    if (diff < 0.0f) {
                        diff = -diff;
                    }
                    if (diff > 0.0001f) {
                        changed++;
                    }
                    j++;
                }

                j = vec_start;
                while (j + (int)vlmax <= vec_end) {
                    size_t vl = vlmax;

                    vfloat32m1_t vcenter = __riscv_vle32_v_f32m1(row_c + j, vl);
                    vfloat32m1_t vup = __riscv_vle32_v_f32m1(row_u + j, vl);
                    vfloat32m1_t vdown = __riscv_vle32_v_f32m1(row_d + j, vl);
                    vfloat32m1_t vleft = __riscv_vle32_v_f32m1(row_c + (j - 1), vl);
                    vfloat32m1_t vright = __riscv_vle32_v_f32m1(row_c + (j + 1), vl);

                    vfloat32m1_t vud = __riscv_vfadd_vv_f32m1(vup, vdown, vl);
                    vfloat32m1_t vlr = __riscv_vfadd_vv_f32m1(vleft, vright, vl);
                    vfloat32m1_t vneigh = __riscv_vfadd_vv_f32m1(vud, vlr, vl);

                    vfloat32m1_t vcenter_w = __riscv_vfmul_vf_f32m1(vcenter, center_weight, vl);
                    vfloat32m1_t vneigh_w = __riscv_vfmul_vf_f32m1(vneigh, neighbor_weight, vl);
                    vfloat32m1_t vupdated = __riscv_vfadd_vv_f32m1(vcenter_w, vneigh_w, vl);

                    __riscv_vse32_v_f32m1(row_out + j, vupdated, vl);

                    vfloat32m1_t vdiff = __riscv_vfsub_vv_f32m1(vupdated, vcenter, vl);
                    vfloat32m1_t vabsdiff = __riscv_vfabs_v_f32m1(vdiff, vl);
                    vbool32_t mm = __riscv_vmfgt_vf_f32m1_b32(vabsdiff, 0.0001f, vl);

                    vuint32m1_t vcnt = __riscv_vmerge_vxm_u32m1(__riscv_vmv_v_x_u32m1(0, vl), 1, mm, vl);
                    vchanged = __riscv_vadd_vv_u32m1(vchanged, vcnt, vl);

                    j += (int)vlmax;
                }

                while (j < block_end_col) {
                    int left = (j > 0) ? (j - 1) : j;
                    int right = (j + 1 < cols) ? (j + 1) : j;

                    float updated = row_c[j] * center_weight;
                    updated += (row_u[j] + row_d[j] + row_c[left] + row_c[right]) * neighbor_weight;
                    row_out[j] = updated;

                    float diff = updated - row_c[j];
                    if (diff < 0.0f) {
                        diff = -diff;
                    }
                    if (diff > 0.0001f) {
                        changed++;
                    }
                    j++;
                }

                i++;
            }

            block_col = block_end_col;
        }

        block_row = block_end_row;
    }

    vuint32m1_t vreduced =
        __riscv_vredsum_vs_u32m1_u32m1(vchanged, __riscv_vmv_v_x_u32m1(0, vlmax), vlmax);
    changed += (int)__riscv_vmv_x_s_u32m1_u32(vreduced);

    return changed;
}

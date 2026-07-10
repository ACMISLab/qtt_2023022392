/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6397
 * Dataset record id: teacher::codenet_aa583abce0bd242d_variant_b::skeleton_first_v1
 * sample_id: codenet_aa583abce0bd242d_variant_b
 * split: train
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
void blocked_gap_stencil(const float *src, float *dst, int rows, int cols, int block_size)
{
    if (rows <= 0 || cols <= 0 || block_size <= 0) {
        return;
    }

    for (int bi = 0; bi < rows; bi += block_size) {
        int i_end = bi + block_size;
        if (i_end > rows) {
            i_end = rows;
        }

        for (int bj = 0; bj < cols; bj += block_size) {
            int j_end = bj + block_size;
            if (j_end > cols) {
                j_end = cols;
            }

            for (int i = bi; i < i_end; ++i) {
                const float *row = src + i * cols;
                float *out_row = dst + i * cols;
                float gap = 0.0f;

                for (int j = bj; j < j_end; ++j) {
                    float north = (i > 0) ? src[(i - 1) * cols + j] : 0.0f;
                    float south = (i + 1 < rows) ? src[(i + 1) * cols + j] : 0.0f;
                    float west = (j > 0) ? row[j - 1] : 0.0f;
                    float east = (j + 1 < cols) ? row[j + 1] : 0.0f;

                    gap += 0.125f * (north + west);
                    out_row[j] = 0.5f * row[j] + 0.125f * (north + south + west + east) + gap;
                    gap = 0.125f * (south + east);
                }

                out_row[j_end - 1] += gap;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void blocked_gap_stencil(const float *src, float *dst, int rows, int cols, int block_size)
{
    if (rows <= 0 || cols <= 0 || block_size <= 0) {
        return;
    }

    for (int bi = 0; bi < rows; bi += block_size) {
        int i_end = bi + block_size;
        if (i_end > rows) {
            i_end = rows;
        }

        for (int bj = 0; bj < cols; bj += block_size) {
            int j_end = bj + block_size;
            if (j_end > cols) {
                j_end = cols;
            }

            for (int i = bi; i < i_end; ++i) {
                const float *row = src + i * cols;
                float *out_row = dst + i * cols;
                float gap = 0.0f;
                int j = bj;

                int vec_start = bj + 1;
                if (vec_start < 1) {
                    vec_start = 1;
                }
                int vec_end = j_end;
                if (vec_end > cols - 1) {
                    vec_end = cols - 1;
                }

                int can_vec = (i > 0) && (i + 1 < rows) && (vec_start < vec_end);
                int prefix_end = can_vec ? vec_start : j_end;

                for (; j < prefix_end; ++j) {
                    float north = (i > 0) ? src[(i - 1) * cols + j] : 0.0f;
                    float south = (i + 1 < rows) ? src[(i + 1) * cols + j] : 0.0f;
                    float west = (j > 0) ? row[j - 1] : 0.0f;
                    float east = (j + 1 < cols) ? row[j + 1] : 0.0f;

                    gap += 0.125f * (north + west);
                    out_row[j] = 0.5f * row[j] + 0.125f * (north + south + west + east) + gap;
                    gap = 0.125f * (south + east);
                }

                if (can_vec) {
                    const float *north_row = src + (i - 1) * cols;
                    const float *south_row = src + (i + 1) * cols;

                    for (; j < vec_end;) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(vec_end - j));

                        vfloat32m1_t vrow = __riscv_vle32_v_f32m1(row + j, vl);
                        vfloat32m1_t vnorth = __riscv_vle32_v_f32m1(north_row + j, vl);
                        vfloat32m1_t vsouth = __riscv_vle32_v_f32m1(south_row + j, vl);
                        float west0 = row[j - 1];
                        float east_last = row[j + (int)vl];
                        vfloat32m1_t vwest = __riscv_vfslide1up_vf_f32m1(vrow, west0, vl);
                        vfloat32m1_t veast = __riscv_vfslide1down_vf_f32m1(vrow, east_last, vl);

                        vfloat32m1_t vsum_ns = __riscv_vfadd_vv_f32m1(vnorth, vsouth, vl);
                        vfloat32m1_t vsum_we = __riscv_vfadd_vv_f32m1(vwest, veast, vl);
                        vfloat32m1_t vsum4 = __riscv_vfadd_vv_f32m1(vsum_ns, vsum_we, vl);
                        vfloat32m1_t vbase = __riscv_vfmul_vf_f32m1(vsum4, 0.125f, vl);

                        vfloat32m1_t vsum_nw = __riscv_vfadd_vv_f32m1(vnorth, vwest, vl);
                        vfloat32m1_t vgap_nw = __riscv_vfmul_vf_f32m1(vsum_nw, 0.125f, vl);

                        float south_prev0 = south_row[j - 1];
                        vfloat32m1_t vsouth_prev = __riscv_vfslide1up_vf_f32m1(vsouth, south_prev0, vl);
                        vfloat32m1_t vgap_in = __riscv_vfmul_vf_f32m1(
                            __riscv_vfadd_vv_f32m1(vsouth_prev, vrow, vl), 0.125f, vl);

                        vfloat32m1_t vout = __riscv_vfadd_vv_f32m1(vbase, vgap_nw, vl);
                        vout = __riscv_vfadd_vv_f32m1(vout, vgap_in, vl);
                        vout = __riscv_vfmacc_vf_f32m1(vout, 0.5f, vrow, vl);

                        __riscv_vse32_v_f32m1(out_row + j, vout, vl);
                        j += (int)vl;
                    }

                    gap = 0.125f * (south_row[vec_end - 1] + row[vec_end]);
                }

                for (; j < j_end; ++j) {
                    float north = (i > 0) ? src[(i - 1) * cols + j] : 0.0f;
                    float south = (i + 1 < rows) ? src[(i + 1) * cols + j] : 0.0f;
                    float west = (j > 0) ? row[j - 1] : 0.0f;
                    float east = (j + 1 < cols) ? row[j + 1] : 0.0f;

                    gap += 0.125f * (north + west);
                    out_row[j] = 0.5f * row[j] + 0.125f * (north + south + west + east) + gap;
                    gap = 0.125f * (south + east);
                }

                out_row[j_end - 1] += gap;
            }
        }
    }
}

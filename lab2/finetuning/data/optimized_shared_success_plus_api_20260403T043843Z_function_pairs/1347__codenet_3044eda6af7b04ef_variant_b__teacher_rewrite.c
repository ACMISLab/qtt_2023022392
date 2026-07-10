/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1347
 * Dataset record id: teacher::codenet_3044eda6af7b04ef_variant_b::grounded_direct_v1
 * sample_id: codenet_3044eda6af7b04ef_variant_b
 * split: train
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
void tiled_box_blur_scalar(const float *input, float *output, int rows, int cols, int tile_h, int tile_w) {
    int bi, bj, i, j, ii, jj;
    if (rows <= 0 || cols <= 0) return;
    if (tile_h <= 0) tile_h = 1;
    if (tile_w <= 0) tile_w = 1;

    for (bi = 0; bi < rows; bi += tile_h) {
        int i_end = bi + tile_h;
        if (i_end > rows) i_end = rows;

        for (bj = 0; bj < cols; bj += tile_w) {
            int j_end = bj + tile_w;
            if (j_end > cols) j_end = cols;

            for (i = bi; i < i_end; ++i) {
                for (j = bj; j < j_end; ++j) {
                    int r0 = i - 1;
                    int r1 = i + 1;
                    int c0 = j - 1;
                    int c1 = j + 1;
                    float sum = 0.0f;
                    int count = 0;

                    if (r0 < 0) r0 = 0;
                    if (c0 < 0) c0 = 0;
                    if (r1 >= rows) r1 = rows - 1;
                    if (c1 >= cols) c1 = cols - 1;

                    for (ii = r0; ii <= r1; ++ii) {
                        int base = ii * cols;
                        for (jj = c0; jj <= c1; ++jj) {
                            sum += input[base + jj];
                            ++count;
                        }
                    }

                    output[i * cols + j] = sum / (float)count;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void tiled_box_blur_scalar(const float *input, float *output, int rows, int cols, int tile_h, int tile_w)
{
    int bi, bj, i, j, ii, jj;
    if (rows <= 0 || cols <= 0) return;
    if (tile_h <= 0) tile_h = 1;
    if (tile_w <= 0) tile_w = 1;

    for (bi = 0; bi < rows; bi += tile_h) {
        int i_end = bi + tile_h;
        if (i_end > rows) i_end = rows;

        for (bj = 0; bj < cols; bj += tile_w) {
            int j_end = bj + tile_w;
            if (j_end > cols) j_end = cols;

            for (i = bi; i < i_end; ++i) {
                int r0 = i - 1;
                int r1 = i + 1;
                if (r0 < 0) r0 = 0;
                if (r1 >= rows) r1 = rows - 1;
                int row_count = r1 - r0 + 1;

                int vec_lo = bj;
                if (vec_lo < 1) vec_lo = 1;
                int vec_hi = j_end;
                {
                    int interior_hi_excl = cols - 1;
                    if (vec_hi > interior_hi_excl) vec_hi = interior_hi_excl;
                }

                for (j = bj; j < vec_lo; ++j) {
                    int c0 = j - 1;
                    int c1 = j + 1;
                    if (c0 < 0) c0 = 0;
                    if (c1 >= cols) c1 = cols - 1;

                    float sum = 0.0f;
                    int count = 0;
                    for (ii = r0; ii <= r1; ++ii) {
                        int base = ii * cols;
                        for (jj = c0; jj <= c1; ++jj) {
                            sum += input[base + jj];
                            ++count;
                        }
                    }
                    output[i * cols + j] = sum / (float)count;
                }

                if (vec_lo < vec_hi) {
                    float inv_count = 1.0f / (float)(row_count * 3);

                    int out_base = i * cols;
                    const float *row0 = input + r0 * cols;
                    int jjv = vec_lo;
                    if (row_count == 1) {
                        while (jjv < vec_hi) {
                            size_t vl = __riscv_vsetvl_e32m1((size_t)(vec_hi - jjv));
                            const float *p0 = row0 + jjv;
                            vfloat32m1_t vsum = __riscv_vle32_v_f32m1(p0 - 1, vl);
                            vsum = __riscv_vfadd_vv_f32m1(vsum, __riscv_vle32_v_f32m1(p0, vl), vl);
                            vsum = __riscv_vfadd_vv_f32m1(vsum, __riscv_vle32_v_f32m1(p0 + 1, vl), vl);
                            __riscv_vse32_v_f32m1(output + out_base + jjv,
                                                  __riscv_vfmul_vf_f32m1(vsum, inv_count, vl), vl);
                            jjv += (int)vl;
                        }
                    } else if (row_count == 2) {
                        const float *row1 = row0 + cols;
                        while (jjv < vec_hi) {
                            size_t vl = __riscv_vsetvl_e32m1((size_t)(vec_hi - jjv));
                            const float *p0 = row0 + jjv;
                            const float *p1 = row1 + jjv;

                            vfloat32m1_t vsum = __riscv_vle32_v_f32m1(p0 - 1, vl);
                            vsum = __riscv_vfadd_vv_f32m1(vsum, __riscv_vle32_v_f32m1(p0, vl), vl);
                            vsum = __riscv_vfadd_vv_f32m1(vsum, __riscv_vle32_v_f32m1(p0 + 1, vl), vl);

                            vsum = __riscv_vfadd_vv_f32m1(vsum, __riscv_vle32_v_f32m1(p1 - 1, vl), vl);
                            vsum = __riscv_vfadd_vv_f32m1(vsum, __riscv_vle32_v_f32m1(p1, vl), vl);
                            vsum = __riscv_vfadd_vv_f32m1(vsum, __riscv_vle32_v_f32m1(p1 + 1, vl), vl);

                            __riscv_vse32_v_f32m1(output + out_base + jjv,
                                                  __riscv_vfmul_vf_f32m1(vsum, inv_count, vl), vl);
                            jjv += (int)vl;
                        }
                    } else {
                        const float *row1 = row0 + cols;
                        const float *row2 = row1 + cols;
                        while (jjv < vec_hi) {
                            size_t vl = __riscv_vsetvl_e32m1((size_t)(vec_hi - jjv));
                            const float *p0 = row0 + jjv;
                            const float *p1 = row1 + jjv;
                            const float *p2 = row2 + jjv;

                            vfloat32m1_t vsum = __riscv_vle32_v_f32m1(p0 - 1, vl);
                            vsum = __riscv_vfadd_vv_f32m1(vsum, __riscv_vle32_v_f32m1(p0, vl), vl);
                            vsum = __riscv_vfadd_vv_f32m1(vsum, __riscv_vle32_v_f32m1(p0 + 1, vl), vl);

                            vsum = __riscv_vfadd_vv_f32m1(vsum, __riscv_vle32_v_f32m1(p1 - 1, vl), vl);
                            vsum = __riscv_vfadd_vv_f32m1(vsum, __riscv_vle32_v_f32m1(p1, vl), vl);
                            vsum = __riscv_vfadd_vv_f32m1(vsum, __riscv_vle32_v_f32m1(p1 + 1, vl), vl);

                            vsum = __riscv_vfadd_vv_f32m1(vsum, __riscv_vle32_v_f32m1(p2 - 1, vl), vl);
                            vsum = __riscv_vfadd_vv_f32m1(vsum, __riscv_vle32_v_f32m1(p2, vl), vl);
                            vsum = __riscv_vfadd_vv_f32m1(vsum, __riscv_vle32_v_f32m1(p2 + 1, vl), vl);

                            __riscv_vse32_v_f32m1(output + out_base + jjv,
                                                  __riscv_vfmul_vf_f32m1(vsum, inv_count, vl), vl);
                            jjv += (int)vl;
                        }
                    }
                }

                for (j = vec_hi; j < j_end; ++j) {
                    int c0 = j - 1;
                    int c1 = j + 1;
                    if (c0 < 0) c0 = 0;
                    if (c1 >= cols) c1 = cols - 1;

                    float sum = 0.0f;
                    int count = 0;
                    for (ii = r0; ii <= r1; ++ii) {
                        int base = ii * cols;
                        for (jj = c0; jj <= c1; ++jj) {
                            sum += input[base + jj];
                            ++count;
                        }
                    }
                    output[i * cols + j] = sum / (float)count;
                }
            }
        }
    }
}

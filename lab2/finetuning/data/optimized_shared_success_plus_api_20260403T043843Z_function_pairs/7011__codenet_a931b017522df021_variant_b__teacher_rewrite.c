/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7011
 * Dataset record id: teacher::codenet_a931b017522df021_variant_b::grounded_direct_v1
 * sample_id: codenet_a931b017522df021_variant_b
 * split: val
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
void blockwise_shuffled_stencil(const float *src, float *dst, int rows, int cols, unsigned int seed)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0) {
        return;
    }

    int order[rows];
    for (int i = 0; i < rows; ++i) {
        order[i] = i;
    }

    for (int i = rows - 1; i > 0; --i) {
        seed = seed * 1664525u + 1013904223u;
        int p = (int)(seed % (unsigned int)(i + 1));
        int t = order[i];
        order[i] = order[p];
        order[p] = t;
    }

    const int block_r = 4;
    const int block_c = 8;
    const float scale = 1.0f / 9.0f;

    for (int rb = 0; rb < rows; rb += block_r) {
        int r_end = rb + block_r;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int cb = 0; cb < cols; cb += block_c) {
            int c_end = cb + block_c;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = rb; r < r_end; ++r) {
                int rr = order[r];
                int rp = order[r > 0 ? r - 1 : r];
                int rn = order[r + 1 < rows ? r + 1 : r];

                const float *row_p = src + rp * cols;
                const float *row_c = src + rr * cols;
                const float *row_n = src + rn * cols;
                float *row_o = dst + rr * cols;

                for (int c = cb; c < c_end; ++c) {
                    int cl = (c > 0) ? (c - 1) : c;
                    int cr = (c + 1 < cols) ? (c + 1) : c;

                    float acc = row_p[cl] + row_p[c] + row_p[cr]
                              + row_c[cl] + row_c[c] + row_c[cr]
                              + row_n[cl] + row_n[c] + row_n[cr];

                    row_o[c] = acc * scale;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void blockwise_shuffled_stencil(const float *src, float *dst, int rows, int cols, unsigned int seed)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0) {
        return;
    }

    int order[rows];
    for (int i = 0; i < rows; ++i) {
        order[i] = i;
    }

    for (int i = rows - 1; i > 0; --i) {
        seed = seed * 1664525u + 1013904223u;
        {
            int p = (int)(seed % (unsigned int)(i + 1));
            int t = order[i];
            order[i] = order[p];
            order[p] = t;
        }
    }

    const int block_r = 4;
    const int block_c = 8;
    const float scale = 1.0f / 9.0f;

    if (src == dst) {
        for (int rb = 0; rb < rows; rb += block_r) {
            int r_end = rb + block_r;
            if (r_end > rows) {
                r_end = rows;
            }

            for (int cb = 0; cb < cols; cb += block_c) {
                int c_end = cb + block_c;
                if (c_end > cols) {
                    c_end = cols;
                }

                for (int r = rb; r < r_end; ++r) {
                    int rr = order[r];
                    int rp = order[r > 0 ? r - 1 : r];
                    int rn = order[r + 1 < rows ? r + 1 : r];

                    const float *row_p = src + rp * cols;
                    const float *row_c = src + rr * cols;
                    const float *row_n = src + rn * cols;
                    float *row_o = dst + rr * cols;

                    for (int c = cb; c < c_end; ++c) {
                        int cl = (c > 0) ? (c - 1) : c;
                        int cr = (c + 1 < cols) ? (c + 1) : c;

                        float acc = row_p[cl] + row_p[c] + row_p[cr]
                                  + row_c[cl] + row_c[c] + row_c[cr]
                                  + row_n[cl] + row_n[c] + row_n[cr];

                        row_o[c] = acc * scale;
                    }
                }
            }
        }
        return;
    }

    for (int rb = 0; rb < rows; rb += block_r) {
        int r_end = rb + block_r;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int cb = 0; cb < cols; cb += block_c) {
            int c_end = cb + block_c;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = rb; r < r_end; ++r) {
                int rr = order[r];
                int rp = order[r > 0 ? r - 1 : r];
                int rn = order[r + 1 < rows ? r + 1 : r];

                const float *row_p = src + rp * cols;
                const float *row_c = src + rr * cols;
                const float *row_n = src + rn * cols;
                float *row_o = dst + rr * cols;

                if (cb == 0) {
                    int c = 0;
                    if (c < c_end) {
                        float acc = row_p[0] + row_p[0] + row_p[(cols > 1) ? 1 : 0]
                                  + row_c[0] + row_c[0] + row_c[(cols > 1) ? 1 : 0]
                                  + row_n[0] + row_n[0] + row_n[(cols > 1) ? 1 : 0];
                        row_o[0] = acc * scale;
                    }
                }

                {
                    int c = (cb > 0) ? cb : 1;
                    int inner_end = (c_end < cols) ? c_end : (cols - 1);

                    while (c < inner_end) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(inner_end - c));

                        vfloat32m1_t p_l = __riscv_vle32_v_f32m1(row_p + c - 1, vl);
                        vfloat32m1_t p_m = __riscv_vle32_v_f32m1(row_p + c, vl);
                        vfloat32m1_t p_r = __riscv_vle32_v_f32m1(row_p + c + 1, vl);

                        vfloat32m1_t c_l = __riscv_vle32_v_f32m1(row_c + c - 1, vl);
                        vfloat32m1_t c_m = __riscv_vle32_v_f32m1(row_c + c, vl);
                        vfloat32m1_t c_r = __riscv_vle32_v_f32m1(row_c + c + 1, vl);

                        vfloat32m1_t n_l = __riscv_vle32_v_f32m1(row_n + c - 1, vl);
                        vfloat32m1_t n_m = __riscv_vle32_v_f32m1(row_n + c, vl);
                        vfloat32m1_t n_r = __riscv_vle32_v_f32m1(row_n + c + 1, vl);

                        vfloat32m1_t sum_p = __riscv_vfadd_vv_f32m1(p_l, p_m, vl);
                        sum_p = __riscv_vfadd_vv_f32m1(sum_p, p_r, vl);
                        vfloat32m1_t sum_c = __riscv_vfadd_vv_f32m1(c_l, c_m, vl);
                        sum_c = __riscv_vfadd_vv_f32m1(sum_c, c_r, vl);
                        vfloat32m1_t sum_n = __riscv_vfadd_vv_f32m1(n_l, n_m, vl);
                        sum_n = __riscv_vfadd_vv_f32m1(sum_n, n_r, vl);
                        vfloat32m1_t sum = __riscv_vfadd_vv_f32m1(sum_p, sum_c, vl);
                        sum = __riscv_vfadd_vv_f32m1(sum, sum_n, vl);
                        sum = __riscv_vfmul_vf_f32m1(sum, scale, vl);

                        __riscv_vse32_v_f32m1(row_o + c, sum, vl);
                        c += (int)vl;
                    }
                }

                if (c_end == cols && cols > 1) {
                    int c = cols - 1;
                    if (c >= cb) {
                        int cl = c - 1;
                        float acc = row_p[cl] + row_p[c] + row_p[c]
                                  + row_c[cl] + row_c[c] + row_c[c]
                                  + row_n[cl] + row_n[c] + row_n[c];
                        row_o[c] = acc * scale;
                    }
                }
            }
        }
    }
}

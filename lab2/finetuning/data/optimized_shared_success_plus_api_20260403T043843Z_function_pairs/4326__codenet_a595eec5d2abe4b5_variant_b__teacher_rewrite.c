/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4326
 * Dataset record id: teacher::codenet_a595eec5d2abe4b5_variant_b::grounded_direct_v1
 * sample_id: codenet_a595eec5d2abe4b5_variant_b
 * split: train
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
void blocked_neighborhood_average(const float *input, float *output, int rows, int cols, int block_h, int block_w) {
    if (rows <= 0 || cols <= 0) {
        return;
    }
    if (block_h <= 0) {
        block_h = 1;
    }
    if (block_w <= 0) {
        block_w = 1;
    }

    int bi = 0;
    while (bi < rows) {
        int i_end = bi + block_h;
        if (i_end > rows) {
            i_end = rows;
        }

        int bj = 0;
        while (bj < cols) {
            int j_end = bj + block_w;
            if (j_end > cols) {
                j_end = cols;
            }

            int i = bi;
            while (i < i_end) {
                int j = bj;
                while (j < j_end) {
                    int center = i * cols + j;
                    if (input[center] == 0.0f) {
                        output[center] = 0.0f;
                        j++;
                        continue;
                    }

                    float acc = 0.0f;
                    int cnt = 0;
                    int di = -1;
                    while (di <= 1) {
                        int ii = i + di;
                        if (ii >= 0 && ii < rows) {
                            int dj = -1;
                            while (dj <= 1) {
                                int jj = j + dj;
                                if (jj >= 0 && jj < cols) {
                                    acc += input[ii * cols + jj];
                                    cnt++;
                                }
                                dj++;
                            }
                        }
                        di++;
                    }

                    output[center] = acc / (float)cnt;
                    j++;
                }
                i++;
            }

            bj = j_end;
        }

        bi = i_end;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void blocked_neighborhood_average(const float *input,
                                  float *output,
                                  int rows,
                                  int cols,
                                  int block_h,
                                  int block_w)
{
    if (rows <= 0 || cols <= 0) {
        return;
    }
    if (block_h <= 0) {
        block_h = 1;
    }
    if (block_w <= 0) {
        block_w = 1;
    }

    int bi = 0;
    while (bi < rows) {
        int i_end = bi + block_h;
        if (i_end > rows) {
            i_end = rows;
        }

        int bj = 0;
        while (bj < cols) {
            int j_end = bj + block_w;
            if (j_end > cols) {
                j_end = cols;
            }

            int i = bi;
            while (i < i_end) {
                if (i > 0 && i + 1 < rows && cols >= 3) {
                    const float *r0 = input + (i - 1) * cols;
                    const float *r1 = input + i * cols;
                    const float *r2 = input + (i + 1) * cols;
                    float *out = output + i * cols;

                    int j = bj;

                    while (j < j_end && (j == 0 || j + 1 >= cols)) {
                        int center = i * cols + j;
                        if (input[center] == 0.0f) {
                            output[center] = 0.0f;
                            j++;
                            continue;
                        }

                        float acc = 0.0f;
                        int cnt = 0;
                        for (int di = -1; di <= 1; ++di) {
                            int ii = i + di;
                            if (ii >= 0 && ii < rows) {
                                for (int dj = -1; dj <= 1; ++dj) {
                                    int jj = j + dj;
                                    if (jj >= 0 && jj < cols) {
                                        acc += input[ii * cols + jj];
                                        cnt++;
                                    }
                                }
                            }
                        }
                        output[center] = acc / (float)cnt;
                        j++;
                    }

                    int j_vec_end = j_end;
                    if (j_vec_end > cols - 1) {
                        j_vec_end = cols - 1;
                    }

                    if (j < 1) {
                        j = 1;
                    }
                    while (j < j_vec_end) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(j_vec_end - j));

                        vfloat32m1_t c = __riscv_vle32_v_f32m1(r1 + j, vl);
                        vbool32_t m_zero = __riscv_vmfeq_vf_f32m1_b32(c, 0.0f, vl);

                        vfloat32m1_t s = __riscv_vle32_v_f32m1(r0 + j - 1, vl);
                        s = __riscv_vfadd_vv_f32m1(s, __riscv_vle32_v_f32m1(r0 + j, vl), vl);
                        s = __riscv_vfadd_vv_f32m1(s, __riscv_vle32_v_f32m1(r0 + j + 1, vl), vl);

                        vfloat32m1_t t = __riscv_vle32_v_f32m1(r1 + j - 1, vl);
                        t = __riscv_vfadd_vv_f32m1(t, c, vl);
                        t = __riscv_vfadd_vv_f32m1(t, __riscv_vle32_v_f32m1(r1 + j + 1, vl), vl);
                        s = __riscv_vfadd_vv_f32m1(s, t, vl);

                        vfloat32m1_t u = __riscv_vle32_v_f32m1(r2 + j - 1, vl);
                        u = __riscv_vfadd_vv_f32m1(u, __riscv_vle32_v_f32m1(r2 + j, vl), vl);
                        u = __riscv_vfadd_vv_f32m1(u, __riscv_vle32_v_f32m1(r2 + j + 1, vl), vl);
                        s = __riscv_vfadd_vv_f32m1(s, u, vl);

                        vfloat32m1_t avg = __riscv_vfdiv_vf_f32m1(s, 9.0f, vl);
                        vfloat32m1_t vout = __riscv_vfmerge_vfm_f32m1(avg, 0.0f, m_zero, vl);
                        __riscv_vse32_v_f32m1(out + j, vout, vl);

                        j += (int)vl;
                    }

                    while (j < j_end) {
                        int center = i * cols + j;
                        if (input[center] == 0.0f) {
                            output[center] = 0.0f;
                            j++;
                            continue;
                        }

                        float acc = 0.0f;
                        int cnt = 0;
                        for (int di = -1; di <= 1; ++di) {
                            int ii = i + di;
                            if (ii >= 0 && ii < rows) {
                                for (int dj = -1; dj <= 1; ++dj) {
                                    int jj = j + dj;
                                    if (jj >= 0 && jj < cols) {
                                        acc += input[ii * cols + jj];
                                        cnt++;
                                    }
                                }
                            }
                        }
                        output[center] = acc / (float)cnt;
                        j++;
                    }
                } else {
                    int j = bj;
                    while (j < j_end) {
                        int center = i * cols + j;
                        if (input[center] == 0.0f) {
                            output[center] = 0.0f;
                            j++;
                            continue;
                        }

                        float acc = 0.0f;
                        int cnt = 0;
                        for (int di = -1; di <= 1; ++di) {
                            int ii = i + di;
                            if (ii >= 0 && ii < rows) {
                                for (int dj = -1; dj <= 1; ++dj) {
                                    int jj = j + dj;
                                    if (jj >= 0 && jj < cols) {
                                        acc += input[ii * cols + jj];
                                        cnt++;
                                    }
                                }
                            }
                        }

                        output[center] = acc / (float)cnt;
                        j++;
                    }
                }
                i++;
            }

            bj = j_end;
        }

        bi = i_end;
    }
}

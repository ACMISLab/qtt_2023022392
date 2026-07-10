/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1995
 * Dataset record id: teacher::codenet_485ade98c39f4dba_variant_b::grounded_direct_v1
 * sample_id: codenet_485ade98c39f4dba_variant_b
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
void fib_tiled_box_filter(const float *src, float *dst, int rows, int cols)
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    int n = (rows < cols) ? rows : cols;
    int fibMMm2 = 0;
    int fibMMm1 = 1;
    int fibM = 1;

    while (fibM < n) {
        fibMMm2 = fibMMm1;
        fibMMm1 = fibM;
        fibM = fibMMm2 + fibMMm1;
    }

    int tile = fibMMm1;
    if (tile < 2) {
        tile = 2;
    }

    int bi = 0;
    while (bi < rows) {
        int i_end = bi + tile;
        if (i_end > rows) {
            i_end = rows;
        }

        int bj = 0;
        while (bj < cols) {
            int j_end = bj + tile;
            if (j_end > cols) {
                j_end = cols;
            }

            int i = bi;
            while (i < i_end) {
                int j = bj;
                while (j < j_end) {
                    float sum = 0.0f;
                    int count = 0;

                    int ni = i - 1;
                    while (ni <= i + 1) {
                        if (ni >= 0 && ni < rows) {
                            int nj = j - 1;
                            while (nj <= j + 1) {
                                if (nj >= 0 && nj < cols) {
                                    sum += src[ni * cols + nj];
                                    count++;
                                }
                                nj++;
                            }
                        }
                        ni++;
                    }

                    dst[i * cols + j] = sum / (float)count;
                    j++;
                }
                i++;
            }

            bj += tile;
        }

        bi += tile;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void fib_tiled_box_filter(const float *src, float *dst, int rows, int cols)
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    int n = (rows < cols) ? rows : cols;
    int fibMMm2 = 0;
    int fibMMm1 = 1;
    int fibM = 1;

    while (fibM < n) {
        fibMMm2 = fibMMm1;
        fibMMm1 = fibM;
        fibM = fibMMm2 + fibMMm1;
    }

    int tile = fibMMm1;
    if (tile < 2) {
        tile = 2;
    }

    const float inv9 = 1.0f / 9.0f;

    int bi = 0;
    while (bi < rows) {
        int i_end = bi + tile;
        if (i_end > rows) {
            i_end = rows;
        }

        int bj = 0;
        while (bj < cols) {
            int j_end = bj + tile;
            if (j_end > cols) {
                j_end = cols;
            }

            int i = bi;
            while (i < i_end) {
                int j = bj;

                if (i > 0 && i < rows - 1) {
                    const float *row0 = src + (i - 1) * cols;
                    const float *row1 = src + i * cols;
                    const float *row2 = src + (i + 1) * cols;
                    float *dst_row = dst + i * cols;
                    int vec_start = (j < 1) ? 1 : j;
                    int vec_end = (j_end > cols - 1) ? (cols - 1) : j_end;

                    while (j < vec_start) {
                        float sum = 0.0f;
                        int count = 0;
                        int ni = i - 1;
                        while (ni <= i + 1) {
                            if (ni >= 0 && ni < rows) {
                                int nj = j - 1;
                                while (nj <= j + 1) {
                                    if (nj >= 0 && nj < cols) {
                                        sum += src[ni * cols + nj];
                                        count++;
                                    }
                                    nj++;
                                }
                            }
                            ni++;
                        }
                        dst_row[j] = sum / (float)count;
                        j++;
                    }

                    int jv = vec_start;
                    while (jv < vec_end) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(vec_end - jv));

                        const float *r0 = row0 + jv;
                        const float *r1 = row1 + jv;
                        const float *r2 = row2 + jv;

                        vfloat32m1_t s00 = __riscv_vle32_v_f32m1(r0 - 1, vl);
                        vfloat32m1_t s01 = __riscv_vle32_v_f32m1(r0, vl);
                        vfloat32m1_t s02 = __riscv_vle32_v_f32m1(r0 + 1, vl);
                        vfloat32m1_t s10 = __riscv_vle32_v_f32m1(r1 - 1, vl);
                        vfloat32m1_t s11 = __riscv_vle32_v_f32m1(r1, vl);
                        vfloat32m1_t s12 = __riscv_vle32_v_f32m1(r1 + 1, vl);
                        vfloat32m1_t s20 = __riscv_vle32_v_f32m1(r2 - 1, vl);
                        vfloat32m1_t s21 = __riscv_vle32_v_f32m1(r2, vl);
                        vfloat32m1_t s22 = __riscv_vle32_v_f32m1(r2 + 1, vl);

                        vfloat32m1_t sum = __riscv_vfadd_vv_f32m1(s00, s01, vl);
                        sum = __riscv_vfadd_vv_f32m1(sum, s02, vl);
                        sum = __riscv_vfadd_vv_f32m1(sum, s10, vl);
                        sum = __riscv_vfadd_vv_f32m1(sum, s11, vl);
                        sum = __riscv_vfadd_vv_f32m1(sum, s12, vl);
                        sum = __riscv_vfadd_vv_f32m1(sum, s20, vl);
                        sum = __riscv_vfadd_vv_f32m1(sum, s21, vl);
                        sum = __riscv_vfadd_vv_f32m1(sum, s22, vl);

                        vfloat32m1_t out = __riscv_vfmul_vf_f32m1(sum, inv9, vl);
                        __riscv_vse32_v_f32m1(dst_row + jv, out, vl);

                        jv += (int)vl;
                    }
                    j = vec_end;
                }

                while (j < j_end) {
                    float sum = 0.0f;
                    int count = 0;
                    int ni = i - 1;
                    while (ni <= i + 1) {
                        if (ni >= 0 && ni < rows) {
                            int nj = j - 1;
                            while (nj <= j + 1) {
                                if (nj >= 0 && nj < cols) {
                                    sum += src[ni * cols + nj];
                                    count++;
                                }
                                nj++;
                            }
                        }
                        ni++;
                    }
                    dst[i * cols + j] = sum / (float)count;
                    j++;
                }

                i++;
            }

            bj += tile;
        }

        bi += tile;
    }
}

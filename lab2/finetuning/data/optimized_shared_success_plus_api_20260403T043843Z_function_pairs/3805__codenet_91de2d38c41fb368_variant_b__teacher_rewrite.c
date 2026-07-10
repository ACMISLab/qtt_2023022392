/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3805
 * Dataset record id: teacher::codenet_91de2d38c41fb368_variant_b::grounded_direct_v1
 * sample_id: codenet_91de2d38c41fb368_variant_b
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
void matrix_block_neighbor_average(const double *src, double *dst, int rows, int cols, int stride, int n)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || stride < cols) {
        return;
    }

    double factor = 1.0;
    for (int step = 1; step < n; ++step) {
        factor *= 1.4;
    }

    int block = (int)factor;
    if (block < 2) {
        block = 2;
    } else if (block > 32) {
        block = 32;
    }

    for (int bi = 0; bi < rows; bi += block) {
        int bi_end = bi + block;
        if (bi_end > rows) {
            bi_end = rows;
        }

        for (int bj = 0; bj < cols; bj += block) {
            int bj_end = bj + block;
            if (bj_end > cols) {
                bj_end = cols;
            }

            for (int i = bi; i < bi_end; ++i) {
                for (int j = bj; j < bj_end; ++j) {
                    double sum = src[i * stride + j];
                    double wsum = 1.0;

                    if (i > 0) {
                        sum += src[(i - 1) * stride + j];
                        wsum += 1.0;
                    }
                    if (i + 1 < rows) {
                        sum += src[(i + 1) * stride + j];
                        wsum += 1.0;
                    }
                    if (j > 0) {
                        sum += src[i * stride + (j - 1)];
                        wsum += 1.0;
                    }
                    if (j + 1 < cols) {
                        sum += src[i * stride + (j + 1)];
                        wsum += 1.0;
                    }

                    if (i > 0 && j > 0) {
                        sum += 0.5 * src[(i - 1) * stride + (j - 1)];
                        wsum += 0.5;
                    }
                    if (i > 0 && j + 1 < cols) {
                        sum += 0.5 * src[(i - 1) * stride + (j + 1)];
                        wsum += 0.5;
                    }
                    if (i + 1 < rows && j > 0) {
                        sum += 0.5 * src[(i + 1) * stride + (j - 1)];
                        wsum += 0.5;
                    }
                    if (i + 1 < rows && j + 1 < cols) {
                        sum += 0.5 * src[(i + 1) * stride + (j + 1)];
                        wsum += 0.5;
                    }

                    dst[i * stride + j] = sum / wsum;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void matrix_block_neighbor_average(const double *src, double *dst, int rows, int cols, int stride, int n)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || stride < cols) {
        return;
    }

    double factor = 1.0;
    for (int step = 1; step < n; ++step) {
        factor *= 1.4;
    }

    int block = (int)factor;
    if (block < 2) {
        block = 2;
    } else if (block > 32) {
        block = 32;
    }

    const double inv7 = 1.0 / 7.0;
    bool overlap = false;
    {
        uintptr_t src_addr = (uintptr_t)src;
        uintptr_t dst_addr = (uintptr_t)dst;
        size_t bytes = (size_t)rows * (size_t)stride * sizeof(double);
        overlap = (src_addr < (dst_addr + bytes)) && (dst_addr < (src_addr + bytes));
    }

    for (int bi = 0; bi < rows; bi += block) {
        int bi_end = bi + block;
        if (bi_end > rows) {
            bi_end = rows;
        }

        for (int bj = 0; bj < cols; bj += block) {
            int bj_end = bj + block;
            if (bj_end > cols) {
                bj_end = cols;
            }

            for (int i = bi; i < bi_end; ++i) {
                int row = i * stride;

                if (i <= 0 || i + 1 >= rows) {
                    for (int j = bj; j < bj_end; ++j) {
                        double sum = src[row + j];
                        double wsum = 1.0;

                        if (i > 0) {
                            sum += src[(i - 1) * stride + j];
                            wsum += 1.0;
                        }
                        if (i + 1 < rows) {
                            sum += src[(i + 1) * stride + j];
                            wsum += 1.0;
                        }
                        if (j > 0) {
                            sum += src[row + (j - 1)];
                            wsum += 1.0;
                        }
                        if (j + 1 < cols) {
                            sum += src[row + (j + 1)];
                            wsum += 1.0;
                        }

                        if (i > 0 && j > 0) {
                            sum += 0.5 * src[(i - 1) * stride + (j - 1)];
                            wsum += 0.5;
                        }
                        if (i > 0 && j + 1 < cols) {
                            sum += 0.5 * src[(i - 1) * stride + (j + 1)];
                            wsum += 0.5;
                        }
                        if (i + 1 < rows && j > 0) {
                            sum += 0.5 * src[(i + 1) * stride + (j - 1)];
                            wsum += 0.5;
                        }
                        if (i + 1 < rows && j + 1 < cols) {
                            sum += 0.5 * src[(i + 1) * stride + (j + 1)];
                            wsum += 0.5;
                        }

                        dst[row + j] = sum / wsum;
                    }
                    continue;
                }

                int interior_start = bj;
                if (interior_start < 1) {
                    interior_start = 1;
                }
                int interior_end = bj_end;
                if (interior_end > cols - 1) {
                    interior_end = cols - 1;
                }

                for (int j = bj; j < interior_start; ++j) {
                    double sum = src[row + j];
                    double wsum = 1.0;

                    sum += src[(i - 1) * stride + j];
                    wsum += 1.0;
                    sum += src[(i + 1) * stride + j];
                    wsum += 1.0;

                    if (j > 0) {
                        sum += src[row + (j - 1)];
                        wsum += 1.0;
                        sum += 0.5 * src[(i - 1) * stride + (j - 1)];
                        wsum += 0.5;
                        sum += 0.5 * src[(i + 1) * stride + (j - 1)];
                        wsum += 0.5;
                    }
                    if (j + 1 < cols) {
                        sum += src[row + (j + 1)];
                        wsum += 1.0;
                        sum += 0.5 * src[(i - 1) * stride + (j + 1)];
                        wsum += 0.5;
                        sum += 0.5 * src[(i + 1) * stride + (j + 1)];
                        wsum += 0.5;
                    }

                    dst[row + j] = sum / wsum;
                }

                int j = interior_start;
                int row_up = (i - 1) * stride;
                int row_dn = (i + 1) * stride;

                if (!overlap) {
                    while (j < interior_end) {
                        size_t vl = __riscv_vsetvl_e64m1((size_t)(interior_end - j));

                        vfloat64m1_t vsum = __riscv_vle64_v_f64m1(src + row + j, vl);
                        vsum = __riscv_vfadd_vv_f64m1(vsum, __riscv_vle64_v_f64m1(src + row_up + j, vl), vl);
                        vsum = __riscv_vfadd_vv_f64m1(vsum, __riscv_vle64_v_f64m1(src + row_dn + j, vl), vl);
                        vsum = __riscv_vfadd_vv_f64m1(vsum, __riscv_vle64_v_f64m1(src + row + (j - 1), vl), vl);
                        vsum = __riscv_vfadd_vv_f64m1(vsum, __riscv_vle64_v_f64m1(src + row + (j + 1), vl), vl);

                        vfloat64m1_t vdiag = __riscv_vle64_v_f64m1(src + row_up + (j - 1), vl);
                        vdiag = __riscv_vfadd_vv_f64m1(vdiag, __riscv_vle64_v_f64m1(src + row_up + (j + 1), vl), vl);
                        vdiag = __riscv_vfadd_vv_f64m1(vdiag, __riscv_vle64_v_f64m1(src + row_dn + (j - 1), vl), vl);
                        vdiag = __riscv_vfadd_vv_f64m1(vdiag, __riscv_vle64_v_f64m1(src + row_dn + (j + 1), vl), vl);
                        vdiag = __riscv_vfmul_vf_f64m1(vdiag, 0.5, vl);

                        vsum = __riscv_vfadd_vv_f64m1(vsum, vdiag, vl);
                        vsum = __riscv_vfmul_vf_f64m1(vsum, inv7, vl);
                        __riscv_vse64_v_f64m1(dst + row + j, vsum, vl);

                        j += (int)vl;
                    }
                }

                for (int jj = j; jj < bj_end; ++jj) {
                    double sum = src[row + jj];
                    double wsum = 1.0;

                    if (i > 0) {
                        sum += src[(i - 1) * stride + jj];
                        wsum += 1.0;
                    }
                    if (i + 1 < rows) {
                        sum += src[(i + 1) * stride + jj];
                        wsum += 1.0;
                    }
                    if (jj > 0) {
                        sum += src[row + (jj - 1)];
                        wsum += 1.0;
                    }
                    if (jj + 1 < cols) {
                        sum += src[row + (jj + 1)];
                        wsum += 1.0;
                    }

                    if (i > 0 && jj > 0) {
                        sum += 0.5 * src[(i - 1) * stride + (jj - 1)];
                        wsum += 0.5;
                    }
                    if (i > 0 && jj + 1 < cols) {
                        sum += 0.5 * src[(i - 1) * stride + (jj + 1)];
                        wsum += 0.5;
                    }
                    if (i + 1 < rows && jj > 0) {
                        sum += 0.5 * src[(i + 1) * stride + (jj - 1)];
                        wsum += 0.5;
                    }
                    if (i + 1 < rows && jj + 1 < cols) {
                        sum += 0.5 * src[(i + 1) * stride + (jj + 1)];
                        wsum += 0.5;
                    }

                    dst[row + jj] = sum / wsum;
                }
            }
        }
    }
}

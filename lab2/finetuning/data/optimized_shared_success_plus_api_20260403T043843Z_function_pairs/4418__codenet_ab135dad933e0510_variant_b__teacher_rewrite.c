/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4418
 * Dataset record id: teacher::codenet_ab135dad933e0510_variant_b::grounded_direct_v1
 * sample_id: codenet_ab135dad933e0510_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
void smooth_blocked_matrix(const int *src, int *dst, int rows, int cols, int block_size)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || block_size <= 0) {
        return;
    }

    for (int br = 0; br < rows; br += block_size) {
        int r_limit = br + block_size;
        if (r_limit > rows) {
            r_limit = rows;
        }

        for (int bc = 0; bc < cols; bc += block_size) {
            int c_limit = bc + block_size;
            if (c_limit > cols) {
                c_limit = cols;
            }

            for (int r = br; r < r_limit; ++r) {
                int row_base = r * cols;
                for (int c = bc; c < c_limit; ++c) {
                    int idx = row_base + c;
                    long sum = (long)src[idx] * 2L;
                    int weight = 2;

                    if (r > 0) {
                        sum += src[idx - cols];
                        ++weight;
                    }
                    if (r + 1 < rows) {
                        sum += src[idx + cols];
                        ++weight;
                    }
                    if (c > 0) {
                        sum += src[idx - 1];
                        ++weight;
                    }
                    if (c + 1 < cols) {
                        sum += src[idx + 1];
                        ++weight;
                    }
                    if (r > 0 && c > 0) {
                        sum += src[idx - cols - 1];
                        ++weight;
                    }
                    if (r > 0 && c + 1 < cols) {
                        sum += src[idx - cols + 1];
                        ++weight;
                    }
                    if (r + 1 < rows && c > 0) {
                        sum += src[idx + cols - 1];
                        ++weight;
                    }
                    if (r + 1 < rows && c + 1 < cols) {
                        sum += src[idx + cols + 1];
                        ++weight;
                    }

                    dst[idx] = (int)(sum / weight);
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void smooth_blocked_matrix(const int *src, int *dst, int rows, int cols, int block_size)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || block_size <= 0) {
        return;
    }

    for (int br = 0; br < rows; br += block_size) {
        int r_limit = br + block_size;
        if (r_limit > rows) {
            r_limit = rows;
        }

        for (int bc = 0; bc < cols; bc += block_size) {
            int c_limit = bc + block_size;
            if (c_limit > cols) {
                c_limit = cols;
            }

            for (int r = br; r < r_limit; ++r) {
                int row_base = r * cols;
                int c = bc;

                if (r > 0 && r + 1 < rows) {
                    int interior_lo = bc > 1 ? bc : 1;
                    int interior_hi = c_limit < (cols - 1) ? c_limit : (cols - 1);

                    for (; c < interior_lo; ++c) {
                        int idx = row_base + c;
                        long sum = (long)src[idx] * 2L;
                        int weight = 2;

                        if (c > 0) {
                            sum += src[idx - 1];
                            ++weight;
                        }
                        if (c + 1 < cols) {
                            sum += src[idx + 1];
                            ++weight;
                        }

                        sum += src[idx - cols];
                        ++weight;
                        sum += src[idx + cols];
                        ++weight;

                        if (c > 0) {
                            sum += src[idx - cols - 1];
                            ++weight;
                            sum += src[idx + cols - 1];
                            ++weight;
                        }
                        if (c + 1 < cols) {
                            sum += src[idx - cols + 1];
                            ++weight;
                            sum += src[idx + cols + 1];
                            ++weight;
                        }

                        dst[idx] = (int)(sum / weight);
                    }

                    while (c < interior_hi) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_hi - c));
                        const int *base = src + row_base + c;

                        vint32m1_t v_center = __riscv_vle32_v_i32m1(base, vl);
                        vint32m1_t v_up = __riscv_vle32_v_i32m1(base - cols, vl);
                        vint32m1_t v_down = __riscv_vle32_v_i32m1(base + cols, vl);
                        vint32m1_t v_left = __riscv_vle32_v_i32m1(base - 1, vl);
                        vint32m1_t v_right = __riscv_vle32_v_i32m1(base + 1, vl);
                        vint32m1_t v_ul = __riscv_vle32_v_i32m1(base - cols - 1, vl);
                        vint32m1_t v_ur = __riscv_vle32_v_i32m1(base - cols + 1, vl);
                        vint32m1_t v_dl = __riscv_vle32_v_i32m1(base + cols - 1, vl);
                        vint32m1_t v_dr = __riscv_vle32_v_i32m1(base + cols + 1, vl);

                        vint32m1_t v_sum = __riscv_vmul_vx_i32m1(v_center, 2, vl);
                        v_sum = __riscv_vadd_vv_i32m1(v_sum, v_up, vl);
                        v_sum = __riscv_vadd_vv_i32m1(v_sum, v_down, vl);
                        v_sum = __riscv_vadd_vv_i32m1(v_sum, v_left, vl);
                        v_sum = __riscv_vadd_vv_i32m1(v_sum, v_right, vl);
                        v_sum = __riscv_vadd_vv_i32m1(v_sum, v_ul, vl);
                        v_sum = __riscv_vadd_vv_i32m1(v_sum, v_ur, vl);
                        v_sum = __riscv_vadd_vv_i32m1(v_sum, v_dl, vl);
                        v_sum = __riscv_vadd_vv_i32m1(v_sum, v_dr, vl);
                        vint32m1_t v_out = __riscv_vdiv_vx_i32m1(v_sum, 10, vl);
                        __riscv_vse32_v_i32m1(dst + row_base + c, v_out, vl);

                        c += (int)vl;
                    }
                }

                for (; c < c_limit; ++c) {
                    int idx = row_base + c;
                    long sum = (long)src[idx] * 2L;
                    int weight = 2;

                    if (r > 0) {
                        sum += src[idx - cols];
                        ++weight;
                    }
                    if (r + 1 < rows) {
                        sum += src[idx + cols];
                        ++weight;
                    }
                    if (c > 0) {
                        sum += src[idx - 1];
                        ++weight;
                    }
                    if (c + 1 < cols) {
                        sum += src[idx + 1];
                        ++weight;
                    }
                    if (r > 0 && c > 0) {
                        sum += src[idx - cols - 1];
                        ++weight;
                    }
                    if (r > 0 && c + 1 < cols) {
                        sum += src[idx - cols + 1];
                        ++weight;
                    }
                    if (r + 1 < rows && c > 0) {
                        sum += src[idx + cols - 1];
                        ++weight;
                    }
                    if (r + 1 < rows && c + 1 < cols) {
                        sum += src[idx + cols + 1];
                        ++weight;
                    }

                    dst[idx] = (int)(sum / weight);
                }
            }
        }
    }
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4170
 * Dataset record id: teacher::codenet_a01f22b605002bef_variant_b::grounded_direct_v1
 * sample_id: codenet_a01f22b605002bef_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
void smooth_matrix_blocked(const int *src, int rows, int cols, int block_rows, int block_cols, int *dst) {
    if (rows <= 0 || cols <= 0) {
        return;
    }
    if (block_rows <= 0) {
        block_rows = 1;
    }
    if (block_cols <= 0) {
        block_cols = 1;
    }

    for (int bi = 0; bi < rows; bi += block_rows) {
        int i_end = bi + block_rows;
        if (i_end > rows) {
            i_end = rows;
        }

        for (int bj = 0; bj < cols; bj += block_cols) {
            int j_end = bj + block_cols;
            if (j_end > cols) {
                j_end = cols;
            }

            for (int i = bi; i < i_end; ++i) {
                for (int j = bj; j < j_end; ++j) {
                    int sum = 0;
                    int count = 0;

                    for (int di = -1; di <= 1; ++di) {
                        int ni = i + di;
                        if (ni < 0 || ni >= rows) {
                            continue;
                        }
                        const int *row_ptr = src + ni * cols;

                        for (int dj = -1; dj <= 1; ++dj) {
                            int nj = j + dj;
                            if (nj < 0 || nj >= cols) {
                                continue;
                            }
                            sum += row_ptr[nj];
                            ++count;
                        }
                    }

                    dst[i * cols + j] = (sum + count / 2) / count;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void smooth_matrix_blocked(const int *src, int rows, int cols, int block_rows, int block_cols, int *dst)
{
    if (rows <= 0 || cols <= 0) {
        return;
    }
    if (block_rows <= 0) {
        block_rows = 1;
    }
    if (block_cols <= 0) {
        block_cols = 1;
    }

    for (int bi = 0; bi < rows; bi += block_rows) {
        int i_end = bi + block_rows;
        if (i_end > rows) {
            i_end = rows;
        }

        for (int bj = 0; bj < cols; bj += block_cols) {
            int j_end = bj + block_cols;
            if (j_end > cols) {
                j_end = cols;
            }

            for (int i = bi; i < i_end; ++i) {
                int *drow = dst + i * cols;
                int j = bj;
                int interior_start = j_end;
                int interior_end = j_end;

                if (i > 0 && i < rows - 1 && cols > 1) {
                    interior_start = (bj < 1) ? 1 : bj;
                    interior_end = (j_end > cols - 1) ? (cols - 1) : j_end;
                }

                for (; j < interior_start; ++j) {
                    int sum = 0;
                    int count = 0;
                    for (int di = -1; di <= 1; ++di) {
                        int ni = i + di;
                        if (ni < 0 || ni >= rows) {
                            continue;
                        }
                        const int *row_ptr = src + ni * cols;
                        for (int dj = -1; dj <= 1; ++dj) {
                            int nj = j + dj;
                            if (nj < 0 || nj >= cols) {
                                continue;
                            }
                            sum += row_ptr[nj];
                            ++count;
                        }
                    }
                    drow[j] = (sum + count / 2) / count;
                }

                if (interior_start < interior_end) {
                    const int *row_m1 = src + (i - 1) * cols;
                    const int *row_0 = src + i * cols;
                    const int *row_p1 = src + (i + 1) * cols;
                    const uint32_t div9_magic = 0x38E38E39u;

                    int jj = interior_start;
                    while (jj < interior_end) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - jj));

                        vint32m1_t a0 = __riscv_vle32_v_i32m1((const int32_t *)(row_m1 + jj - 1), vl);
                        vint32m1_t a1 = __riscv_vle32_v_i32m1((const int32_t *)(row_m1 + jj), vl);
                        vint32m1_t a2 = __riscv_vle32_v_i32m1((const int32_t *)(row_m1 + jj + 1), vl);

                        vint32m1_t b0 = __riscv_vle32_v_i32m1((const int32_t *)(row_0 + jj - 1), vl);
                        vint32m1_t b1 = __riscv_vle32_v_i32m1((const int32_t *)(row_0 + jj), vl);
                        vint32m1_t b2 = __riscv_vle32_v_i32m1((const int32_t *)(row_0 + jj + 1), vl);

                        vint32m1_t c0 = __riscv_vle32_v_i32m1((const int32_t *)(row_p1 + jj - 1), vl);
                        vint32m1_t c1 = __riscv_vle32_v_i32m1((const int32_t *)(row_p1 + jj), vl);
                        vint32m1_t c2 = __riscv_vle32_v_i32m1((const int32_t *)(row_p1 + jj + 1), vl);

                        vint32m1_t sum = __riscv_vadd_vv_i32m1(a0, a1, vl);
                        sum = __riscv_vadd_vv_i32m1(sum, a2, vl);
                        sum = __riscv_vadd_vv_i32m1(sum, b0, vl);
                        sum = __riscv_vadd_vv_i32m1(sum, b1, vl);
                        sum = __riscv_vadd_vv_i32m1(sum, b2, vl);
                        sum = __riscv_vadd_vv_i32m1(sum, c0, vl);
                        sum = __riscv_vadd_vv_i32m1(sum, c1, vl);
                        sum = __riscv_vadd_vv_i32m1(sum, c2, vl);

                        vint32m1_t bias = __riscv_vmv_v_x_i32m1(4, vl);
                        sum = __riscv_vadd_vv_i32m1(sum, bias, vl);

                        vint32m1_t sign = __riscv_vsra_vx_i32m1(sum, 31, vl);
                        vint32m1_t abs_sum =
                            __riscv_vsub_vv_i32m1(__riscv_vxor_vv_i32m1(sum, sign, vl), sign, vl);
                        vuint32m1_t abs_u = __riscv_vreinterpret_v_i32m1_u32m1(abs_sum);
                        vuint32m1_t prod_hi = __riscv_vmulhu_vx_u32m1(abs_u, div9_magic, vl);
                        vuint32m1_t q_abs = __riscv_vsrl_vx_u32m1(prod_hi, 1, vl);
                        vint32m1_t q = __riscv_vreinterpret_v_u32m1_i32m1(q_abs);
                        q = __riscv_vsub_vv_i32m1(__riscv_vxor_vv_i32m1(q, sign, vl), sign, vl);
                        __riscv_vse32_v_i32m1((int32_t *)(drow + jj), q, vl);

                        jj += (int)vl;
                    }

                    j = interior_end;
                }

                for (; j < j_end; ++j) {
                    int sum = 0;
                    int count = 0;
                    for (int di = -1; di <= 1; ++di) {
                        int ni = i + di;
                        if (ni < 0 || ni >= rows) {
                            continue;
                        }
                        const int *row_ptr = src + ni * cols;
                        for (int dj = -1; dj <= 1; ++dj) {
                            int nj = j + dj;
                            if (nj < 0 || nj >= cols) {
                                continue;
                            }
                            sum += row_ptr[nj];
                            ++count;
                        }
                    }
                    drow[j] = (sum + count / 2) / count;
                }
            }
        }
    }
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3500
 * Dataset record id: teacher::codenet_8552c22e2720bb7e_variant_b::grounded_direct_v1
 * sample_id: codenet_8552c22e2720bb7e_variant_b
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
int summarize_target_blocks(const int *matrix, int rows, int cols, int target,
                            int block_h, int block_w,
                            int *diag_hits, int *offdiag_hits, int *neighbor_accum) {
    if (!matrix || !diag_hits || !offdiag_hits || !neighbor_accum ||
        rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return -1;
    }

    *diag_hits = 0;
    *offdiag_hits = 0;
    *neighbor_accum = 0;

    int total_hits = 0;

    for (int bi = 0; bi < rows; bi += block_h) {
        int i_end = bi + block_h;
        if (i_end > rows) {
            i_end = rows;
        }

        for (int bj = 0; bj < cols; bj += block_w) {
            int j_end = bj + block_w;
            if (j_end > cols) {
                j_end = cols;
            }

            for (int i = bi; i < i_end; ++i) {
                for (int j = bj; j < j_end; ++j) {
                    int idx = i * cols + j;
                    if (matrix[idx] != target) {
                        continue;
                    }

                    total_hits++;
                    if (i == j) {
                        (*diag_hits)++;
                    } else {
                        (*offdiag_hits)++;
                    }

                    int local_neighbors = 0;
                    for (int di = -1; di <= 1; ++di) {
                        int ni = i + di;
                        if (ni < 0 || ni >= rows) {
                            continue;
                        }
                        for (int dj = -1; dj <= 1; ++dj) {
                            int nj = j + dj;
                            if ((di == 0 && dj == 0) || nj < 0 || nj >= cols) {
                                continue;
                            }
                            if (matrix[ni * cols + nj] == target) {
                                local_neighbors++;
                            }
                        }
                    }
                    *neighbor_accum += local_neighbors;
                }
            }
        }
    }

    return total_hits;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int summarize_target_blocks(const int *matrix, int rows, int cols, int target,
                            int block_h, int block_w,
                            int *diag_hits, int *offdiag_hits, int *neighbor_accum)
{
    if (!matrix || !diag_hits || !offdiag_hits || !neighbor_accum ||
        rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return -1;
    }

    int diag = 0;
    {
        int d_end = (rows < cols) ? rows : cols;
        for (int i = 0; i < d_end; ++i) {
            if (matrix[i * cols + i] == target) {
                diag++;
            }
        }
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)cols);
    vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vlmax);
    vint32m1_t vacc_hits = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vacc_nei = __riscv_vmv_v_x_i32m1(0, vlmax);

    int scalar_hits = 0;
    int scalar_nei = 0;

    for (int i = 0; i < rows; ++i) {
        if (i == 0 || i == rows - 1 || cols < 3) {
            for (int j = 0; j < cols; ++j) {
                int idx = i * cols + j;
                if (matrix[idx] != target) {
                    continue;
                }
                scalar_hits++;

                int local_neighbors = 0;
                for (int di = -1; di <= 1; ++di) {
                    int ni = i + di;
                    if (ni < 0 || ni >= rows) {
                        continue;
                    }
                    for (int dj = -1; dj <= 1; ++dj) {
                        int nj = j + dj;
                        if ((di == 0 && dj == 0) || nj < 0 || nj >= cols) {
                            continue;
                        }
                        if (matrix[ni * cols + nj] == target) {
                            local_neighbors++;
                        }
                    }
                }
                scalar_nei += local_neighbors;
            }
            continue;
        }

        {
            int j = 0;
            {
                int idx = i * cols;
                if (matrix[idx] == target) {
                    scalar_hits++;
                    int local_neighbors = 0;
                    for (int di = -1; di <= 1; ++di) {
                        int ni = i + di;
                        if (ni < 0 || ni >= rows) {
                            continue;
                        }
                        for (int dj = -1; dj <= 1; ++dj) {
                            int nj = j + dj;
                            if ((di == 0 && dj == 0) || nj < 0 || nj >= cols) {
                                continue;
                            }
                            if (matrix[ni * cols + nj] == target) {
                                local_neighbors++;
                            }
                        }
                    }
                    scalar_nei += local_neighbors;
                }
            }

            if (cols > 1) {
                j = cols - 1;
                int idx = i * cols + j;
                if (matrix[idx] == target) {
                    scalar_hits++;
                    int local_neighbors = 0;
                    for (int di = -1; di <= 1; ++di) {
                        int ni = i + di;
                        if (ni < 0 || ni >= rows) {
                            continue;
                        }
                        for (int dj = -1; dj <= 1; ++dj) {
                            int nj = j + dj;
                            if ((di == 0 && dj == 0) || nj < 0 || nj >= cols) {
                                continue;
                            }
                            if (matrix[ni * cols + nj] == target) {
                                local_neighbors++;
                            }
                        }
                    }
                    scalar_nei += local_neighbors;
                }
            }
        }

        const int32_t *row_above = (const int32_t *)&matrix[(i - 1) * cols];
        const int32_t *row = (const int32_t *)&matrix[i * cols];
        const int32_t *row_below = (const int32_t *)&matrix[(i + 1) * cols];

        int j = 1;
        int j_end = cols - 1;
        while (j < j_end) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(j_end - j));

            const int32_t *p_above = row_above + j;
            const int32_t *p = row + j;
            const int32_t *p_below = row_below + j;

            vint32m1_t vcenter = __riscv_vle32_v_i32m1(p, vl);
            vbool32_t m_hit = __riscv_vmseq_vx_i32m1_b32(vcenter, target, vl);
            vacc_hits = __riscv_vadd_vv_i32m1_m(m_hit, vacc_hits, vone, vl);

            vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, vl);

            vint32m1_t v = __riscv_vle32_v_i32m1(p_above - 1, vl);
            vbool32_t m = __riscv_vmseq_vx_i32m1_b32(v, target, vl);
            vcnt = __riscv_vadd_vv_i32m1_m(m, vcnt, vone, vl);

            v = __riscv_vle32_v_i32m1(p_above, vl);
            m = __riscv_vmseq_vx_i32m1_b32(v, target, vl);
            vcnt = __riscv_vadd_vv_i32m1_m(m, vcnt, vone, vl);

            v = __riscv_vle32_v_i32m1(p_above + 1, vl);
            m = __riscv_vmseq_vx_i32m1_b32(v, target, vl);
            vcnt = __riscv_vadd_vv_i32m1_m(m, vcnt, vone, vl);

            v = __riscv_vle32_v_i32m1(p - 1, vl);
            m = __riscv_vmseq_vx_i32m1_b32(v, target, vl);
            vcnt = __riscv_vadd_vv_i32m1_m(m, vcnt, vone, vl);

            v = __riscv_vle32_v_i32m1(p + 1, vl);
            m = __riscv_vmseq_vx_i32m1_b32(v, target, vl);
            vcnt = __riscv_vadd_vv_i32m1_m(m, vcnt, vone, vl);

            v = __riscv_vle32_v_i32m1(p_below - 1, vl);
            m = __riscv_vmseq_vx_i32m1_b32(v, target, vl);
            vcnt = __riscv_vadd_vv_i32m1_m(m, vcnt, vone, vl);

            v = __riscv_vle32_v_i32m1(p_below, vl);
            m = __riscv_vmseq_vx_i32m1_b32(v, target, vl);
            vcnt = __riscv_vadd_vv_i32m1_m(m, vcnt, vone, vl);

            v = __riscv_vle32_v_i32m1(p_below + 1, vl);
            m = __riscv_vmseq_vx_i32m1_b32(v, target, vl);
            vcnt = __riscv_vadd_vv_i32m1_m(m, vcnt, vone, vl);

            vacc_nei = __riscv_vadd_vv_i32m1_m(m_hit, vacc_nei, vcnt, vl);

            j += (int)vl;
        }
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, 1);

    int vec_hits = 0;
    vint32m1_t vhits = __riscv_vredsum_vs_i32m1_i32m1(vacc_hits, vzero, vlmax);
    __riscv_vse32_v_i32m1(&vec_hits, vhits, 1);

    int vec_nei = 0;
    vint32m1_t vnei = __riscv_vredsum_vs_i32m1_i32m1(vacc_nei, vzero, vlmax);
    __riscv_vse32_v_i32m1(&vec_nei, vnei, 1);

    int total_hits = scalar_hits + vec_hits;
    *diag_hits = diag;
    *offdiag_hits = total_hits - diag;
    *neighbor_accum = scalar_nei + vec_nei;
    return total_hits;
}

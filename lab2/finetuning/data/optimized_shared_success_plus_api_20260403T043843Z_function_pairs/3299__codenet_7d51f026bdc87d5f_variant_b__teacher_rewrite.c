/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3299
 * Dataset record id: teacher::codenet_7d51f026bdc87d5f_variant_b::grounded_direct_v1
 * sample_id: codenet_7d51f026bdc87d5f_variant_b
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
int tiled_neighbor_match_count(const int *lhs, const int *rhs, int rows, int cols) {
    if (lhs == 0 || rhs == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    int matches = 0;
    for (int br = 0; br < rows; br += 4) {
        int r_end = br + 4;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += 4) {
            int c_end = bc + 4;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    int v = lhs[r * cols + c];
                    for (int dr = -1; dr <= 1; ++dr) {
                        int nr = r + dr;
                        if (nr < 0 || nr >= rows) {
                            continue;
                        }

                        for (int dc = -1; dc <= 1; ++dc) {
                            int nc = c + dc;
                            if (nc < 0 || nc >= cols) {
                                continue;
                            }
                            if (dr == 0 && dc == 0) {
                                continue;
                            }
                            if (v == rhs[nr * cols + nc]) {
                                ++matches;
                            }
                        }
                    }
                }
            }
        }
    }

    return matches;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int tiled_neighbor_match_count(const int *lhs, const int *rhs, int rows, int cols)
{
    if (lhs == 0 || rhs == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    int matches = 0;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)cols);
    if (vlmax == 0) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        const int *lhs_row = lhs + r * cols;

        for (int dr = -1; dr <= 1; ++dr) {
            int nr = r + dr;
            if (nr < 0 || nr >= rows) {
                continue;
            }
            const int *rhs_row = rhs + nr * cols;

            for (int dc = -1; dc <= 1; ++dc) {
                if (dr == 0 && dc == 0) {
                    continue;
                }

                int c_begin = 0;
                int c_end = cols;
                if (dc < 0) {
                    c_begin = -dc;
                } else if (dc > 0) {
                    c_end = cols - dc;
                }

                int c = c_begin;
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
                vint32m1_t vacc = vzero;

                while (c + (int)vlmax <= c_end) {
                    vint32m1_t v_lhs = __riscv_vle32_v_i32m1((const int32_t *)(lhs_row + c), vlmax);
                    vint32m1_t v_rhs = __riscv_vle32_v_i32m1((const int32_t *)(rhs_row + c + dc), vlmax);
                    vbool32_t meq = __riscv_vmseq_vv_i32m1_b32(v_lhs, v_rhs, vlmax);
                    vint32m1_t vincr = __riscv_vmerge_vxm_i32m1(vzero, 1, meq, vlmax);
                    vacc = __riscv_vadd_vv_i32m1(vacc, vincr, vlmax);
                    c += (int)vlmax;
                }

                vint32m1_t vtotal = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
                matches += __riscv_vmv_x_s_i32m1_i32(vtotal);

                while (c < c_end) {
                    if (lhs_row[c] == rhs_row[c + dc]) {
                        ++matches;
                    }
                    ++c;
                }
            }
        }
    }

    return matches;
}

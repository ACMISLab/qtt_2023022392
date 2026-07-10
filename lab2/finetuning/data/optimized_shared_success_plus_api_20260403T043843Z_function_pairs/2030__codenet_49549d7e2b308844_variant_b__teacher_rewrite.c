/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2030
 * Dataset record id: teacher::codenet_49549d7e2b308844_variant_b::grounded_direct_v1
 * sample_id: codenet_49549d7e2b308844_variant_b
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
int measure_local_permutation_cost(int rows, int cols, const int lhs[rows][cols], const int rhs[rows][cols])
{
    int cost = 0;
    int bi, bj, i, j, ni, nj;

    for (bi = 0; bi < rows; bi += 2) {
        for (bj = 0; bj < cols; bj += 2) {
            int block_hits = 0;

            for (i = bi; i < bi + 2 && i < rows; ++i) {
                for (j = bj; j < bj + 2 && j < cols; ++j) {
                    int found = 0;

                    for (ni = i - 1; ni <= i + 1; ++ni) {
                        if (ni < 0 || ni >= rows) {
                            continue;
                        }
                        for (nj = j - 1; nj <= j + 1; ++nj) {
                            if (nj < 0 || nj >= cols) {
                                continue;
                            }
                            if (lhs[i][j] == rhs[ni][nj]) {
                                found = 1;
                                if (ni != i || nj != j) {
                                    cost += (ni > i ? ni - i : i - ni) + (nj > j ? nj - j : j - nj);
                                }
                                ++block_hits;
                                break;
                            }
                        }
                        if (found) {
                            break;
                        }
                    }

                    if (!found) {
                        cost += 4;
                    }
                }
            }

            if (block_hits == 0) {
                cost += 3;
            }
        }
    }

    return cost;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int measure_local_permutation_cost(int rows, int cols, const int lhs[rows][cols], const int rhs[rows][cols])
{
    int cost = 0;

    for (int bi = 0; bi < rows; bi += 2) {
        for (int bj = 0; bj < cols; bj += 2) {
            int block_hits = 0;

            for (int i = bi; i < bi + 2 && i < rows; ++i) {
                for (int j = bj; j < bj + 2 && j < cols; ++j) {
                    int target = lhs[i][j];
                    int found = 0;

                    for (int ni = i - 1; ni <= i + 1; ++ni) {
                        if (ni < 0 || ni >= rows) {
                            continue;
                        }

                        int nj_lo = j - 1;
                        int nj_hi = j + 1;
                        if (nj_lo < 0) {
                            nj_lo = 0;
                        }
                        if (nj_hi >= cols) {
                            nj_hi = cols - 1;
                        }

                        int width = nj_hi - nj_lo + 1;
                        size_t vl = __riscv_vsetvl_e32m1((size_t)width);
                        vint32m1_t v_rhs = __riscv_vle32_v_i32m1(&rhs[ni][nj_lo], vl);
                        vbool32_t m = __riscv_vmseq_vx_i32m1_b32(v_rhs, target, vl);
                        long first = __riscv_vfirst_m_b32(m, vl);
                        if (first >= 0) {
                            int nj = nj_lo + (int)first;
                            found = 1;
                            if (ni != i || nj != j) {
                                int di = (ni > i) ? (ni - i) : (i - ni);
                                int dj = (nj > j) ? (nj - j) : (j - nj);
                                cost += di + dj;
                            }
                            ++block_hits;
                            break;
                        }
                    }

                    if (!found) {
                        cost += 4;
                    }
                }
            }

            if (block_hits == 0) {
                cost += 3;
            }
        }
    }

    return cost;
}

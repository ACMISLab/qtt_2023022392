/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0581
 * Dataset record id: teacher::codenet_21d451d8ac3fdcd2_variant_b::skeleton_first_v1
 * sample_id: codenet_21d451d8ac3fdcd2_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
 * profile_bucket: vec1d_int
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
void matrix_cross_neighborhood_score(const int *grid, int n, int m, int *ones_rows, int *ones_cols, int *score) {
    if (!grid || !ones_rows || !ones_cols || !score || n <= 0 || m <= 0) {
        return;
    }

    for (int i = 0; i < n; ++i) {
        ones_rows[i] = 0;
    }
    for (int j = 0; j < m; ++j) {
        ones_cols[j] = 0;
    }

    for (int i = 0; i < n; ++i) {
        int base = i * m;
        for (int j = 0; j < m; ++j) {
            int is_one = (grid[base + j] == 1) ? 1 : 0;
            ones_rows[i] += is_one;
            ones_cols[j] += is_one;
        }
    }

    const int block = 8;
    for (int bi = 0; bi < n; bi += block) {
        int i_end = bi + block;
        if (i_end > n) {
            i_end = n;
        }

        for (int bj = 0; bj < m; bj += block) {
            int j_end = bj + block;
            if (j_end > m) {
                j_end = m;
            }

            for (int i = bi; i < i_end; ++i) {
                int base = i * m;
                for (int j = bj; j < j_end; ++j) {
                    int center = (grid[base + j] == 1) ? 1 : 0;
                    int neighborhood = 0;

                    int r0 = (i > 0) ? (i - 1) : i;
                    int r1 = (i + 1 < n) ? (i + 1) : i;
                    int c0 = (j > 0) ? (j - 1) : j;
                    int c1 = (j + 1 < m) ? (j + 1) : j;

                    for (int r = r0; r <= r1; ++r) {
                        int nbase = r * m;
                        for (int c = c0; c <= c1; ++c) {
                            neighborhood += (grid[nbase + c] == 1) ? 1 : 0;
                        }
                    }

                    score[base + j] = (ones_rows[i] - center) + (ones_cols[j] - center) + neighborhood;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void matrix_cross_neighborhood_score(const int *grid, int n, int m, int *ones_rows, int *ones_cols, int *score)
{
    if (!grid || !ones_rows || !ones_cols || !score || n <= 0 || m <= 0) {
        return;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(ones_rows + i, vz, vl);
        i += (int)vl;
    }

    for (int j = 0; j < m; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(m - j));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(ones_cols + j, vz, vl);
        j += (int)vl;
    }

    for (int i = 0; i < n; ++i) {
        int base = i * m;
        int row_sum = 0;
        for (int j = 0; j < m; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(m - j));
            vint32m1_t vg = __riscv_vle32_v_i32m1(grid + base + j, vl);
            vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vg, 1, vl);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vis = __riscv_vmerge_vvm_i32m1(vzero, __riscv_vmv_v_x_i32m1(1, vl), meq, vl);

            vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vis, vzero, vl);
            row_sum += __riscv_vmv_x_s_i32m1_i32(vsum);

            vint32m1_t vcols = __riscv_vle32_v_i32m1(ones_cols + j, vl);
            vcols = __riscv_vadd_vv_i32m1(vcols, vis, vl);
            __riscv_vse32_v_i32m1(ones_cols + j, vcols, vl);

            j += (int)vl;
        }
        ones_rows[i] = row_sum;
    }

    if (n <= 2 || m <= 2) {
        for (int i = 0; i < n; ++i) {
            int base = i * m;
            for (int j = 0; j < m; ++j) {
                int center = (grid[base + j] == 1) ? 1 : 0;
                int neighborhood = 0;

                int r0 = (i > 0) ? (i - 1) : i;
                int r1 = (i + 1 < n) ? (i + 1) : i;
                int c0 = (j > 0) ? (j - 1) : j;
                int c1 = (j + 1 < m) ? (j + 1) : j;

                for (int r = r0; r <= r1; ++r) {
                    int nbase = r * m;
                    for (int c = c0; c <= c1; ++c) {
                        neighborhood += (grid[nbase + c] == 1) ? 1 : 0;
                    }
                }

                score[base + j] = (ones_rows[i] - center) + (ones_cols[j] - center) + neighborhood;
            }
        }
        return;
    }

    {
        int i = 0;
        int base = 0;
        for (int j = 0; j < m; ++j) {
            int center = (grid[base + j] == 1) ? 1 : 0;
            int neighborhood = 0;

            int r0 = i;
            int r1 = 1;
            int c0 = (j > 0) ? (j - 1) : j;
            int c1 = (j + 1 < m) ? (j + 1) : j;

            for (int r = r0; r <= r1; ++r) {
                int nbase = r * m;
                for (int c = c0; c <= c1; ++c) {
                    neighborhood += (grid[nbase + c] == 1) ? 1 : 0;
                }
            }

            score[base + j] = (ones_rows[i] - center) + (ones_cols[j] - center) + neighborhood;
        }
    }

    for (int i = 1; i < n - 1; ++i) {
        int base = i * m;

        for (int edge = 0; edge < 2; ++edge) {
            int j = edge ? (m - 1) : 0;
            int center = (grid[base + j] == 1) ? 1 : 0;
            int neighborhood = 0;

            int r0 = i - 1;
            int r1 = i + 1;
            int c0 = (j > 0) ? (j - 1) : j;
            int c1 = (j + 1 < m) ? (j + 1) : j;

            for (int r = r0; r <= r1; ++r) {
                int nbase = r * m;
                for (int c = c0; c <= c1; ++c) {
                    neighborhood += (grid[nbase + c] == 1) ? 1 : 0;
                }
            }

            score[base + j] = (ones_rows[i] - center) + (ones_cols[j] - center) + neighborhood;
        }

        int j = 1;
        for (; j < m - 1; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(m - 1 - j));
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);

            int bprev = (i - 1) * m;
            int bcur = base;
            int bnext = (i + 1) * m;

            vint32m1_t vg_prev = __riscv_vle32_v_i32m1(grid + bprev + j, vl);
            vint32m1_t vg_cur = __riscv_vle32_v_i32m1(grid + bcur + j, vl);
            vint32m1_t vg_next = __riscv_vle32_v_i32m1(grid + bnext + j, vl);

            vint32m1_t veq_prev = __riscv_vmerge_vvm_i32m1(vzero, vone, __riscv_vmseq_vx_i32m1_b32(vg_prev, 1, vl), vl);
            vint32m1_t veq_cur = __riscv_vmerge_vvm_i32m1(vzero, vone, __riscv_vmseq_vx_i32m1_b32(vg_cur, 1, vl), vl);
            vint32m1_t veq_next = __riscv_vmerge_vvm_i32m1(vzero, vone, __riscv_vmseq_vx_i32m1_b32(vg_next, 1, vl), vl);

            int lp = (grid[bprev + j - 1] == 1) ? 1 : 0;
            int rp = (grid[bprev + j + (int)vl] == 1) ? 1 : 0;
            int lc = (grid[bcur + j - 1] == 1) ? 1 : 0;
            int rc = (grid[bcur + j + (int)vl] == 1) ? 1 : 0;
            int ln = (grid[bnext + j - 1] == 1) ? 1 : 0;
            int rn = (grid[bnext + j + (int)vl] == 1) ? 1 : 0;

            vint32m1_t hprev = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(__riscv_vslide1up_vx_i32m1(veq_prev, lp, vl), veq_prev, vl),
                                                      __riscv_vslide1down_vx_i32m1(veq_prev, rp, vl), vl);
            vint32m1_t hcur = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(__riscv_vslide1up_vx_i32m1(veq_cur, lc, vl), veq_cur, vl),
                                                     __riscv_vslide1down_vx_i32m1(veq_cur, rc, vl), vl);
            vint32m1_t hnext = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(__riscv_vslide1up_vx_i32m1(veq_next, ln, vl), veq_next, vl),
                                                      __riscv_vslide1down_vx_i32m1(veq_next, rn, vl), vl);
            vint32m1_t vneigh = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(hprev, hcur, vl), hnext, vl);

            vint32m1_t vcols = __riscv_vle32_v_i32m1(ones_cols + j, vl);
            vint32m1_t vrow = __riscv_vmv_v_x_i32m1(ones_rows[i], vl);
            vint32m1_t vcenter2 = __riscv_vadd_vv_i32m1(veq_cur, veq_cur, vl);

            vint32m1_t vscore = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(vrow, vcols, vl), vneigh, vl);
            vscore = __riscv_vsub_vv_i32m1(vscore, vcenter2, vl);
            __riscv_vse32_v_i32m1(score + bcur + j, vscore, vl);

            j += (int)vl;
        }
    }

    {
        int i = n - 1;
        int base = i * m;
        for (int j = 0; j < m; ++j) {
            int center = (grid[base + j] == 1) ? 1 : 0;
            int neighborhood = 0;

            int r0 = i - 1;
            int r1 = i;
            int c0 = (j > 0) ? (j - 1) : j;
            int c1 = (j + 1 < m) ? (j + 1) : j;

            for (int r = r0; r <= r1; ++r) {
                int nbase = r * m;
                for (int c = c0; c <= c1; ++c) {
                    neighborhood += (grid[nbase + c] == 1) ? 1 : 0;
                }
            }

            score[base + j] = (ones_rows[i] - center) + (ones_cols[j] - center) + neighborhood;
        }
    }
}

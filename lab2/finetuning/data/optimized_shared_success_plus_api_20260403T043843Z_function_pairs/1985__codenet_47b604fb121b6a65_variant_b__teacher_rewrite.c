/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1985
 * Dataset record id: teacher::codenet_47b604fb121b6a65_variant_b::grounded_direct_v1
 * sample_id: codenet_47b604fb121b6a65_variant_b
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
int blocked_neighbor_relaxation(int *grid, int rows, int cols, int stride, int block, int *scratch) {
    int bi, bj, i, j;
    int changed = 0;

    if (!grid || !scratch || rows <= 0 || cols <= 0 || stride < cols || block <= 0) {
        return 0;
    }

    for (bi = 0; bi < rows; bi += block) {
        int i_end = bi + block;
        if (i_end > rows) {
            i_end = rows;
        }

        for (bj = 0; bj < cols; bj += block) {
            int j_end = bj + block;
            if (j_end > cols) {
                j_end = cols;
            }

            for (i = bi; i < i_end; ++i) {
                int base = i * stride;
                for (j = bj; j < j_end; ++j) {
                    int idx = base + j;
                    int sum = grid[idx];
                    int count = 1;

                    if (i > 0) {
                        sum += grid[idx - stride];
                        ++count;
                    }
                    if (i + 1 < rows) {
                        sum += grid[idx + stride];
                        ++count;
                    }
                    if (j > 0) {
                        sum += grid[idx - 1];
                        ++count;
                    }
                    if (j + 1 < cols) {
                        sum += grid[idx + 1];
                        ++count;
                    }

                    scratch[idx] = sum / count;
                }
            }
        }
    }

    for (i = 0; i < rows; ++i) {
        int base = i * stride;
        for (j = 0; j < cols; ++j) {
            int idx = base + j;
            if (grid[idx] != scratch[idx]) {
                ++changed;
            }
            grid[idx] = scratch[idx];
        }
    }

    return changed;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int blocked_neighbor_relaxation(int *grid, int rows, int cols, int stride, int block, int *scratch)
{
    if (!grid || !scratch || rows <= 0 || cols <= 0 || stride < cols || block <= 0) {
        return 0;
    }

    if (grid == scratch) {
        int changed = 0;

        for (int bi = 0; bi < rows; bi += block) {
            int i_end = bi + block;
            if (i_end > rows) {
                i_end = rows;
            }

            for (int bj = 0; bj < cols; bj += block) {
                int j_end = bj + block;
                if (j_end > cols) {
                    j_end = cols;
                }

                for (int i = bi; i < i_end; ++i) {
                    int base = i * stride;
                    for (int j = bj; j < j_end; ++j) {
                        int idx = base + j;
                        int sum = grid[idx];
                        int count = 1;

                        if (i > 0) {
                            sum += grid[idx - stride];
                            ++count;
                        }
                        if (i + 1 < rows) {
                            sum += grid[idx + stride];
                            ++count;
                        }
                        if (j > 0) {
                            sum += grid[idx - 1];
                            ++count;
                        }
                        if (j + 1 < cols) {
                            sum += grid[idx + 1];
                            ++count;
                        }

                        scratch[idx] = sum / count;
                    }
                }
            }
        }

        for (int i = 0; i < rows; ++i) {
            int base = i * stride;
            for (int j = 0; j < cols; ++j) {
                int idx = base + j;
                if (grid[idx] != scratch[idx]) {
                    ++changed;
                }
                grid[idx] = scratch[idx];
            }
        }

        return changed;
    }

    for (int i = 0; i < rows; ++i) {
        int base = i * stride;

        if (i > 0 && i + 1 < rows && cols >= 3) {
            int idx0 = base;
            int sum0 = grid[idx0] + grid[idx0 - stride] + grid[idx0 + stride] + grid[idx0 + 1];
            scratch[idx0] = sum0 / 4;

            for (int j = 1; j < cols - 1; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - j));

                const int32_t *p = (const int32_t *)(grid + base + j);
                vint32m1_t vc = __riscv_vle32_v_i32m1(p, vl);
                vint32m1_t vu = __riscv_vle32_v_i32m1(p - stride, vl);
                vint32m1_t vd = __riscv_vle32_v_i32m1(p + stride, vl);
                vint32m1_t vlft = __riscv_vle32_v_i32m1(p - 1, vl);
                vint32m1_t vrgt = __riscv_vle32_v_i32m1(p + 1, vl);

                vint32m1_t vsum = __riscv_vadd_vv_i32m1(vc, vu, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vd, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vlft, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vrgt, vl);

                vint32m1_t vavg = __riscv_vdiv_vx_i32m1(vsum, 5, vl);
                __riscv_vse32_v_i32m1((int32_t *)(scratch + base + j), vavg, vl);

                j += (int)vl;
            }

            int last_j = cols - 1;
            int idx1 = base + last_j;
            int sum1 = grid[idx1] + grid[idx1 - stride] + grid[idx1 + stride] + grid[idx1 - 1];
            scratch[idx1] = sum1 / 4;
        } else {
            for (int j = 0; j < cols; ++j) {
                int idx = base + j;
                int sum = grid[idx];
                int count = 1;

                if (i > 0) {
                    sum += grid[idx - stride];
                    ++count;
                }
                if (i + 1 < rows) {
                    sum += grid[idx + stride];
                    ++count;
                }
                if (j > 0) {
                    sum += grid[idx - 1];
                    ++count;
                }
                if (j + 1 < cols) {
                    sum += grid[idx + 1];
                    ++count;
                }

                scratch[idx] = sum / count;
            }
        }
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)cols);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < rows; ++i) {
        int base = i * stride;
        for (int j = 0; j < cols; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - j));

            const int32_t *pg = (const int32_t *)(grid + base + j);
            const int32_t *ps = (const int32_t *)(scratch + base + j);

            vint32m1_t vg = __riscv_vle32_v_i32m1(pg, vl);
            vint32m1_t vs = __riscv_vle32_v_i32m1(ps, vl);

            vbool32_t mdiff = __riscv_vmsne_vv_i32m1_b32(vg, vs, vl);

            vint32m1_t vtmp = __riscv_vmv_v_x_i32m1(0, vl);
            vtmp = __riscv_vadd_vx_i32m1_m(mdiff, vtmp, 1, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, vtmp, vl);

            __riscv_vse32_v_i32m1((int32_t *)(grid + base + j), vs, vl);

            j += (int)vl;
        }
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int changed = __riscv_vmv_x_s_i32m1_i32(vred);

    return changed;
}

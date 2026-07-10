/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0304
 * Dataset record id: teacher::codenet_00f58a2770d13064_variant_b::grounded_direct_v1
 * sample_id: codenet_00f58a2770d13064_variant_b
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
int build_plane_neighbor_score(const int grid[10][10], int n, int score[10][10]) {
    int active_cells = 0;
    for (int bi = 0; bi < 10; bi += 2) {
        for (int bj = 0; bj < 10; bj += 2) {
            for (int i = bi; i < bi + 2 && i < 10; ++i) {
                for (int j = bj; j < bj + 2 && j < 10; ++j) {
                    int acc = 0;
                    for (int k = 0; k < 10; ++k) {
                        int t = n - i - j - k;
                        if (t >= 0 && t < 10) {
                            const int *row = grid[k];
                            acc += row[t];
                            if (k > 0) {
                                acc += grid[k - 1][t];
                            }
                            if (k + 1 < 10) {
                                acc += grid[k + 1][t];
                            }
                        }
                    }
                    score[i][j] = acc;
                    if (acc > 0) {
                        active_cells++;
                    }
                }
            }
        }
    }
    return active_cells;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_plane_neighbor_score(const int grid[10][10], int n, int score[10][10])
{
    int active_cells = 0;
    const ptrdiff_t diag_byte_stride = (ptrdiff_t)9 * (ptrdiff_t)sizeof(int);
    for (int bi = 0; bi < 10; bi += 2) {
        for (int bj = 0; bj < 10; bj += 2) {
            for (int i = bi; i < bi + 2 && i < 10; ++i) {
                for (int j = bj; j < bj + 2 && j < 10; ++j) {
                    int acc = 0;
                    int base = n - i - j;
                    int ks = base - 9;
                    if (ks < 0) ks = 0;
                    int ke = base;
                    if (ke > 9) ke = 9;

                    if (ks <= ke) {
                        if (ks == 0) {
                            int t = base;
                            if ((unsigned)t < 10u) {
                                acc += grid[0][t];
                                acc += grid[1][t];
                            }
                            ks = 1;
                        }

                        if (ke == 9) {
                            int t = base - 9;
                            if ((unsigned)t < 10u) {
                                acc += grid[9][t];
                                acc += grid[8][t];
                            }
                            ke = 8;
                        }

                        if (ks <= ke) {
                            int t_start = base - ks;
                            const int32_t *p_up = (const int32_t *)&grid[ks - 1][t_start];
                            const int32_t *p_mid = (const int32_t *)&grid[ks][t_start];
                            const int32_t *p_dn = (const int32_t *)&grid[ks + 1][t_start];
                            int remaining = ke - ks + 1;

                            while (remaining > 0) {
                                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                                vint32m1_t vup = __riscv_vlse32_v_i32m1(p_up, diag_byte_stride, vl);
                                vint32m1_t vmid = __riscv_vlse32_v_i32m1(p_mid, diag_byte_stride, vl);
                                vint32m1_t vdn = __riscv_vlse32_v_i32m1(p_dn, diag_byte_stride, vl);

                                vint32m1_t vsum = __riscv_vadd_vv_i32m1(vup, vmid, vl);
                                vsum = __riscv_vadd_vv_i32m1(vsum, vdn, vl);

                                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                                vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vl);
                                int tmp = 0;
                                __riscv_vse32_v_i32m1((int32_t *)&tmp, vred, 1);
                                acc += tmp;

                                ptrdiff_t elem_step = (ptrdiff_t)vl * (ptrdiff_t)9;
                                p_up += elem_step;
                                p_mid += elem_step;
                                p_dn += elem_step;
                                remaining -= (int)vl;
                            }
                        }
                    }
                    score[i][j] = acc;
                    if (acc > 0) {
                        active_cells++;
                    }
                }
            }
        }
    }
    return active_cells;
}

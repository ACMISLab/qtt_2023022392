/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4428
 * Dataset record id: teacher::codenet_ab72f23fdfc4b072_variant_b::grounded_direct_v1
 * sample_id: codenet_ab72f23fdfc4b072_variant_b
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
void build_grid_distance_matrix(const int *height, int rows, int cols, int *dist, int unreachable, int block_size, int relax_rounds)
{
    int n = rows * cols;
    if (n <= 0) {
        return;
    }
    if (block_size <= 0) {
        block_size = 1;
    }
    if (relax_rounds <= 0) {
        relax_rounds = 1;
    }

    for (int i = 0; i < n; ++i) {
        int row_base = i * n;
        for (int j = 0; j < n; ++j) {
            dist[row_base + j] = unreachable;
        }
        dist[row_base + i] = 0;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int u = r * cols + c;
            int hu = height[u];

            if (c + 1 < cols) {
                int v = u + 1;
                int d = hu - height[v];
                if (d < 0) {
                    d = -d;
                }
                d += 1;
                dist[u * n + v] = d;
                dist[v * n + u] = d;
            }

            if (r + 1 < rows) {
                int v = u + cols;
                int d = hu - height[v];
                if (d < 0) {
                    d = -d;
                }
                d += 1;
                dist[u * n + v] = d;
                dist[v * n + u] = d;
            }
        }
    }

    for (int round = 0; round < relax_rounds; ++round) {
        for (int kk = 0; kk < n; kk += block_size) {
            int k_end = kk + block_size;
            if (k_end > n) {
                k_end = n;
            }

            for (int i = 0; i < n; ++i) {
                int irow = i * n;
                for (int j = 0; j < n; ++j) {
                    int best = dist[irow + j];
                    for (int k = kk; k < k_end; ++k) {
                        int ik = dist[irow + k];
                        int kj = dist[k * n + j];
                        if (ik == unreachable || kj == unreachable) {
                            continue;
                        }
                        long long candidate = (long long)ik + (long long)kj;
                        if (candidate < (long long)best) {
                            best = (int)candidate;
                        }
                    }
                    dist[irow + j] = best;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void build_grid_distance_matrix(const int *height, int rows, int cols, int *dist, int unreachable, int block_size, int relax_rounds)
{
    int n = rows * cols;
    if (n <= 0) {
        return;
    }
    if (block_size <= 0) {
        block_size = 1;
    }
    if (relax_rounds <= 0) {
        relax_rounds = 1;
    }

    for (int i = 0; i < n; ++i) {
        int *row_ptr = dist + i * n;
        int remain = n;
        int offset = 0;
        while (remain > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remain);
            vint32m1_t vfill = __riscv_vmv_v_x_i32m1(unreachable, vl);
            __riscv_vse32_v_i32m1(row_ptr + offset, vfill, vl);
            offset += (int)vl;
            remain -= (int)vl;
        }
        row_ptr[i] = 0;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int u = r * cols + c;
            int hu = height[u];

            if (c + 1 < cols) {
                int v = u + 1;
                int d = hu - height[v];
                if (d < 0) {
                    d = -d;
                }
                d += 1;
                dist[u * n + v] = d;
                dist[v * n + u] = d;
            }

            if (r + 1 < rows) {
                int v = u + cols;
                int d = hu - height[v];
                if (d < 0) {
                    d = -d;
                }
                d += 1;
                dist[u * n + v] = d;
                dist[v * n + u] = d;
            }
        }
    }

    for (int round = 0; round < relax_rounds; ++round) {
        for (int kk = 0; kk < n; kk += block_size) {
            int k_end = kk + block_size;
            if (k_end > n) {
                k_end = n;
            }

            for (int i = 0; i < n; ++i) {
                int *irow_ptr = dist + i * n;

                for (int j = 0; j < n; ) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j));
                    vint32m1_t vbest = __riscv_vle32_v_i32m1(irow_ptr + j, vl);

                    for (int k = kk; k < k_end; ++k) {
                        int ik = irow_ptr[k];
                        if (ik == unreachable) {
                            continue;
                        }

                        const int *krow_ptr = dist + k * n + j;
                        vint32m1_t vkj = __riscv_vle32_v_i32m1(krow_ptr, vl);

                        vbool32_t m_kj_eq_unreach =
                            __riscv_vmseq_vx_i32m1_b32(vkj, unreachable, vl);
                        vbool32_t m_kj_valid = __riscv_vmnot_m_b32(m_kj_eq_unreach, vl);

                        vint64m2_t vkj64 = __riscv_vwadd_vx_i64m2(vkj, 0, vl);
                        vint64m2_t vcand64 = __riscv_vadd_vx_i64m2(vkj64, (long long)ik, vl);
                        vint64m2_t vbest64 = __riscv_vwadd_vx_i64m2(vbest, 0, vl);

                        vbool32_t m_cand_lt_best =
                            __riscv_vmslt_vv_i64m2_b32(vcand64, vbest64, vl);
                        vbool32_t m_update =
                            __riscv_vmand_mm_b32(m_kj_valid, m_cand_lt_best, vl);

                        vint32m1_t vcand32 = __riscv_vadd_vx_i32m1(vkj, ik, vl);
                        vint32m1_t vdelta = __riscv_vsub_vv_i32m1(vcand32, vbest, vl);
                        vbest = __riscv_vadd_vv_i32m1_m(m_update, vbest, vdelta, vl);
                    }

                    __riscv_vse32_v_i32m1(irow_ptr + j, vbest, vl);
                    j += (int)vl;
                }
            }
        }
    }
}

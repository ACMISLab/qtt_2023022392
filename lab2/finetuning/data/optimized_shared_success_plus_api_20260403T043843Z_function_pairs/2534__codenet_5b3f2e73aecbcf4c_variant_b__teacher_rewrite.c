/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2534
 * Dataset record id: teacher::codenet_5b3f2e73aecbcf4c_variant_b::grounded_direct_v1
 * sample_id: codenet_5b3f2e73aecbcf4c_variant_b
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
void compute_blocked_shortest_paths(const int *edges, int *dist, int n, int block_size) {
    if (edges == 0 || dist == 0 || n <= 0) return;
    if (block_size < 1) block_size = 1;

    const int INF = 1000000000;

    for (int i = 0; i < n; ++i) {
        int row = i * n;
        for (int j = 0; j < n; ++j) {
            int w = edges[row + j];
            if (i == j) {
                dist[row + j] = 0;
            } else if (w < 0) {
                dist[row + j] = INF;
            } else {
                dist[row + j] = w;
            }
        }
    }

    for (int bk = 0; bk < n; bk += block_size) {
        int kend = bk + block_size;
        if (kend > n) kend = n;

        for (int bi = 0; bi < n; bi += block_size) {
            int iend = bi + block_size;
            if (iend > n) iend = n;

            for (int bj = 0; bj < n; bj += block_size) {
                int jend = bj + block_size;
                if (jend > n) jend = n;

                for (int k = bk; k < kend; ++k) {
                    int row_k = k * n;
                    for (int i = bi; i < iend; ++i) {
                        int row_i = i * n;
                        int ik = dist[row_i + k];
                        if (ik >= INF) continue;

                        for (int j = bj; j < jend; ++j) {
                            int kj = dist[row_k + j];
                            if (kj >= INF) continue;

                            long long alt = (long long)ik + (long long)kj;
                            if (alt < (long long)dist[row_i + j]) {
                                dist[row_i + j] = (alt > INF) ? INF : (int)alt;
                            }
                        }
                    }
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void compute_blocked_shortest_paths(const int *edges, int *dist, int n, int block_size)
{
    if (edges == 0 || dist == 0 || n <= 0) return;
    if (block_size < 1) block_size = 1;

    const int INF = 1000000000;

    for (int i = 0; i < n; ++i) {
        int row = i * n;
        for (int j = 0; j < n; ++j) {
            int w = edges[row + j];
            if (i == j) {
                dist[row + j] = 0;
            } else if (w < 0) {
                dist[row + j] = INF;
            } else {
                dist[row + j] = w;
            }
        }
    }

    for (int bk = 0; bk < n; bk += block_size) {
        int kend = bk + block_size;
        if (kend > n) kend = n;

        for (int bi = 0; bi < n; bi += block_size) {
            int iend = bi + block_size;
            if (iend > n) iend = n;

            for (int bj = 0; bj < n; bj += block_size) {
                int jend = bj + block_size;
                if (jend > n) jend = n;

                for (int k = bk; k < kend; ++k) {
                    int row_k = k * n;
                    for (int i = bi; i < iend; ++i) {
                        int row_i = i * n;
                        int *dist_row_i = dist + row_i;
                        const int *dist_row_k = dist + row_k;
                        int ik = dist_row_i[k];
                        if (ik >= INF) continue;

                        for (int j = bj; j < jend; ) {
                            size_t vl = __riscv_vsetvl_e32m1((size_t)(jend - j));
                            const int32_t *pk = (const int32_t *)(dist_row_k + j);
                            int32_t *pi = (int32_t *)(dist_row_i + j);

                            vint32m1_t vkj = __riscv_vle32_v_i32m1(pk, vl);
                            vbool32_t m_kj = __riscv_vmslt_vx_i32m1_b32(vkj, INF, vl);

                            vint32m1_t valt = __riscv_vadd_vx_i32m1(vkj, ik, vl);
                            vint32m1_t vclamp = __riscv_vmin_vx_i32m1(valt, INF, vl);

                            vint32m1_t vij = __riscv_vle32_v_i32m1(pi, vl);
                            vbool32_t m_lt = __riscv_vmslt_vv_i32m1_b32(vclamp, vij, vl);
                            vbool32_t m_upd = __riscv_vmand_mm_b32(m_kj, m_lt, vl);
                            __riscv_vse32_v_i32m1_m(m_upd, pi, vclamp, vl);

                            j += (int)vl;
                        }
                    }
                }
            }
        }
    }
}

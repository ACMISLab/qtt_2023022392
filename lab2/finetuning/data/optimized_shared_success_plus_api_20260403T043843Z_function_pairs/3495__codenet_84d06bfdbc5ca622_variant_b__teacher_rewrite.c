/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3495
 * Dataset record id: teacher::codenet_84d06bfdbc5ca622_variant_b::grounded_direct_v1
 * sample_id: codenet_84d06bfdbc5ca622_variant_b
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
void blocked_floyd_warshall(const int *graph, int n, int block, int *dist)
{
    if (graph == 0 || dist == 0 || n <= 0) {
        return;
    }

    if (block <= 0) {
        block = 16;
    }

    const int INF = 1000000000;

    for (int i = 0; i < n; ++i) {
        int row = i * n;
        for (int j = 0; j < n; ++j) {
            int w = graph[row + j];
            if (i == j) {
                dist[row + j] = 0;
            } else if (w < 0) {
                dist[row + j] = INF;
            } else {
                dist[row + j] = w;
            }
        }
    }

    for (int kb = 0; kb < n; kb += block) {
        int k_end = kb + block;
        if (k_end > n) {
            k_end = n;
        }

        for (int ib = 0; ib < n; ib += block) {
            int i_end = ib + block;
            if (i_end > n) {
                i_end = n;
            }

            for (int jb = 0; jb < n; jb += block) {
                int j_end = jb + block;
                if (j_end > n) {
                    j_end = n;
                }

                for (int k = kb; k < k_end; ++k) {
                    int k_row = k * n;
                    for (int i = ib; i < i_end; ++i) {
                        int i_row = i * n;
                        int dik = dist[i_row + k];
                        if (dik >= INF) {
                            continue;
                        }

                        for (int j = jb; j < j_end; ++j) {
                            int dkj = dist[k_row + j];
                            if (dkj >= INF) {
                                continue;
                            }

                            int candidate = dik + dkj;
                            if (candidate < dist[i_row + j]) {
                                dist[i_row + j] = candidate;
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
void blocked_floyd_warshall(const int *graph, int n, int block, int *dist)
{
    if (graph == 0 || dist == 0 || n <= 0) {
        return;
    }

    if (block <= 0) {
        block = 16;
    }

    const int INF = 1000000000;

    for (int i = 0; i < n; ++i) {
        int row = i * n;
        for (int j = 0; j < n; ++j) {
            int w = graph[row + j];
            if (i == j) {
                dist[row + j] = 0;
            } else if (w < 0) {
                dist[row + j] = INF;
            } else {
                dist[row + j] = w;
            }
        }
    }

    for (int kb = 0; kb < n; kb += block) {
        int k_end = kb + block;
        if (k_end > n) {
            k_end = n;
        }

        for (int ib = 0; ib < n; ib += block) {
            int i_end = ib + block;
            if (i_end > n) {
                i_end = n;
            }

            for (int jb = 0; jb < n; jb += block) {
                int j_end = jb + block;
                if (j_end > n) {
                    j_end = n;
                }

                for (int k = kb; k < k_end; ++k) {
                    int k_row = k * n;
                    for (int i = ib; i < i_end; ++i) {
                        int i_row = i * n;
                        int dik = dist[i_row + k];
                        if (dik >= INF) {
                            continue;
                        }

                        for (int j = jb; j < j_end; ) {
                            size_t vl = __riscv_vsetvl_e32m1((size_t)(j_end - j));
                            const int32_t *dist_kj = (const int32_t *)(dist + k_row + j);
                            int32_t *dist_ij = (int32_t *)(dist + i_row + j);

                            vint32m1_t v_dkj = __riscv_vle32_v_i32m1(dist_kj, vl);
                            vbool32_t m_valid = __riscv_vmslt_vx_i32m1_b32(v_dkj, INF, vl);

                            vint32m1_t v_dij = __riscv_vle32_v_i32m1(dist_ij, vl);
                            vint32m1_t v_candidate = __riscv_vadd_vx_i32m1(v_dkj, (int32_t)dik, vl);
                            vbool32_t m_better = __riscv_vmslt_vv_i32m1_b32(v_candidate, v_dij, vl);
                            vbool32_t m_update = __riscv_vmand_mm_b32(m_valid, m_better, vl);

                            vint32m1_t v_new = __riscv_vmerge_vvm_i32m1(v_dij, v_candidate, m_update, vl);
                            __riscv_vse32_v_i32m1(dist_ij, v_new, vl);

                            j += (int)vl;
                        }
                    }
                }
            }
        }
    }
}

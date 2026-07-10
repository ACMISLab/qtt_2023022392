/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4569
 * Dataset record id: teacher::codenet_b069dfa419f269a9_variant_b::grounded_direct_v1
 * sample_id: codenet_b069dfa419f269a9_variant_b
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
void matrix_minplus_closure_blocked(const int *weights, int *dist, int n, int tile, int inf) {
    if (n <= 0) {
        return;
    }
    if (tile <= 0) {
        tile = 1;
    }

    int total = n * n;
    for (int idx = 0; idx < total; ++idx) {
        dist[idx] = weights[idx];
    }

    for (int i = 0; i < n; ++i) {
        int d = i * n + i;
        if (dist[d] > 0) {
            dist[d] = 0;
        }
    }

    for (int bk = 0; bk < n; bk += tile) {
        int kend = bk + tile;
        if (kend > n) {
            kend = n;
        }

        for (int bi = 0; bi < n; bi += tile) {
            int iend = bi + tile;
            if (iend > n) {
                iend = n;
            }

            for (int bj = 0; bj < n; bj += tile) {
                int jend = bj + tile;
                if (jend > n) {
                    jend = n;
                }

                for (int k = bk; k < kend; ++k) {
                    int krow = k * n;

                    for (int i = bi; i < iend; ++i) {
                        int irow = i * n;
                        int dik = dist[irow + k];
                        if (dik >= inf) {
                            continue;
                        }

                        for (int j = bj; j < jend; ++j) {
                            int dkj = dist[krow + j];
                            if (dkj >= inf) {
                                continue;
                            }

                            int alt = dik + dkj;
                            if (alt < dist[irow + j]) {
                                dist[irow + j] = alt;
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
void matrix_minplus_closure_blocked(const int *weights, int *dist, int n, int tile, int inf)
{
    if (n <= 0) {
        return;
    }
    if (tile <= 0) {
        tile = 1;
    }

    int total = n * n;
    for (int idx = 0; idx < total;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - idx));
        vint32m1_t vsrc = __riscv_vle32_v_i32m1(weights + idx, vl);
        __riscv_vse32_v_i32m1(dist + idx, vsrc, vl);
        idx += (int)vl;
    }

    for (int i = 0; i < n; ++i) {
        int d = i * n + i;
        if (dist[d] > 0) {
            dist[d] = 0;
        }
    }

    for (int bk = 0; bk < n; bk += tile) {
        int kend = bk + tile;
        if (kend > n) {
            kend = n;
        }

        for (int bi = 0; bi < n; bi += tile) {
            int iend = bi + tile;
            if (iend > n) {
                iend = n;
            }

            for (int bj = 0; bj < n; bj += tile) {
                int jend = bj + tile;
                if (jend > n) {
                    jend = n;
                }

                for (int k = bk; k < kend; ++k) {
                    int krow = k * n;

                    for (int i = bi; i < iend; ++i) {
                        int irow = i * n;
                        int dik = dist[irow + k];
                        if (dik >= inf) {
                            continue;
                        }

                        for (int j = bj; j < jend;) {
                            size_t vl = __riscv_vsetvl_e32m1((size_t)(jend - j));
                            int *dist_k = dist + krow + j;
                            int *dist_i = dist + irow + j;

                            vint32m1_t v_dkj = __riscv_vle32_v_i32m1(dist_k, vl);
                            vbool32_t m_valid = __riscv_vmslt_vx_i32m1_b32(v_dkj, inf, vl);

                            vint32m1_t v_dij = __riscv_vle32_v_i32m1(dist_i, vl);
                            vint32m1_t v_alt = __riscv_vadd_vx_i32m1(v_dkj, dik, vl);

                            vbool32_t m_improve = __riscv_vmslt_vv_i32m1_b32(v_alt, v_dij, vl);
                            m_improve = __riscv_vmand_mm_b32(m_valid, m_improve, vl);
                            vint32m1_t v_new = __riscv_vmerge_vvm_i32m1(v_dij, v_alt, m_improve, vl);
                            __riscv_vse32_v_i32m1(dist_i, v_new, vl);

                            j += (int)vl;
                        }
                    }
                }
            }
        }
    }
}

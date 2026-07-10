/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3992
 * Dataset record id: teacher::codenet_99413bb47c26f892_variant_b::grounded_direct_v1
 * sample_id: codenet_99413bb47c26f892_variant_b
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
void blocked_minplus_relaxation(int *dist, int n, int tile) {
    const int INF = 0x3f3f3f3f;

    if (n <= 0) {
        return;
    }
    if (tile <= 0) {
        tile = 16;
    }

    for (int kk = 0; kk < n; kk += tile) {
        int kend = kk + tile;
        if (kend > n) {
            kend = n;
        }

        for (int ii = 0; ii < n; ii += tile) {
            int iend = ii + tile;
            if (iend > n) {
                iend = n;
            }

            for (int jj = 0; jj < n; jj += tile) {
                int jend = jj + tile;
                if (jend > n) {
                    jend = n;
                }

                for (int k = kk; k < kend; ++k) {
                    int krow = k * n;

                    for (int i = ii; i < iend; ++i) {
                        int ik = dist[i * n + k];
                        if (ik >= INF) {
                            continue;
                        }

                        int irow = i * n;
                        for (int j = jj; j < jend; ++j) {
                            int kj = dist[krow + j];
                            if (kj >= INF) {
                                continue;
                            }

                            long long cand = (long long)ik + (long long)kj;
                            int idx = irow + j;
                            if (cand < (long long)dist[idx]) {
                                dist[idx] = (int)cand;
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
void blocked_minplus_relaxation(int *dist, int n, int tile)
{
    const int32_t INF = 0x3f3f3f3f;

    if (n <= 0) {
        return;
    }
    if (tile <= 0) {
        tile = 16;
    }

    for (int kk = 0; kk < n; kk += tile) {
        int kend = kk + tile;
        if (kend > n) {
            kend = n;
        }

        for (int ii = 0; ii < n; ii += tile) {
            int iend = ii + tile;
            if (iend > n) {
                iend = n;
            }

            for (int jj = 0; jj < n; jj += tile) {
                int jend = jj + tile;
                if (jend > n) {
                    jend = n;
                }

                for (int k = kk; k < kend; ++k) {
                    int krow = k * n;

                    for (int i = ii; i < iend; ++i) {
                        int32_t ik = (int32_t)dist[i * n + k];
                        if (ik >= INF) {
                            continue;
                        }

                        int irow = i * n;
                        for (int j = jj; j < jend; ) {
                            size_t vl = __riscv_vsetvl_e32m1((size_t)(jend - j));

                            const int32_t *kj_ptr = (const int32_t *)(dist + krow + j);
                            int32_t *d_ptr = (int32_t *)(dist + irow + j);

                            vint32m1_t vkj = __riscv_vle32_v_i32m1(kj_ptr, vl);
                            vbool32_t m_ok = __riscv_vmslt_vx_i32m1_b32(vkj, INF, vl);

                            vint32m1_t vold = __riscv_vle32_v_i32m1(d_ptr, vl);
                            vint32m1_t vcand = __riscv_vadd_vx_i32m1(vkj, ik, vl);

                            vbool32_t m_upd =
                                __riscv_vmand_mm_b32(m_ok, __riscv_vmslt_vv_i32m1_b32(vcand, vold, vl), vl);
                            __riscv_vse32_v_i32m1_m(m_upd, d_ptr, vcand, vl);

                            j += (int)vl;
                        }
                    }
                }
            }
        }
    }
}

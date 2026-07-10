/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4731
 * Dataset record id: teacher::codenet_b7f8162f7b42d0f8_variant_b::grounded_direct_v1
 * sample_id: codenet_b7f8162f7b42d0f8_variant_b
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
void blocked_dense_relaxation(int n, const int mat[n][n], int dist[n], int scratch[n], int rounds, int block)
{
    int iter, bi, bj, u, v;

    if (n <= 0 || rounds <= 0) {
        return;
    }
    if (block <= 0) {
        block = 16;
    }

    for (iter = 0; iter < rounds; ++iter) {
        int changed = 0;

        for (v = 0; v < n; ++v) {
            scratch[v] = dist[v];
        }

        for (bi = 0; bi < n; bi += block) {
            int u_end = bi + block;
            if (u_end > n) {
                u_end = n;
            }

            for (bj = 0; bj < n; bj += block) {
                int v_end = bj + block;
                if (v_end > n) {
                    v_end = n;
                }

                for (u = bi; u < u_end; ++u) {
                    int du = dist[u];
                    if (du < 0) {
                        continue;
                    }

                    for (v = bj; v < v_end; ++v) {
                        int w = mat[u][v];
                        if (w > 0) {
                            int cand = du + w;
                            if (scratch[v] < 0 || cand < scratch[v]) {
                                scratch[v] = cand;
                                changed = 1;
                            }
                        }
                    }
                }
            }
        }

        for (v = 0; v < n; ++v) {
            dist[v] = scratch[v];
        }

        if (!changed) {
            break;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void blocked_dense_relaxation(int n, const int mat[n][n], int dist[n], int scratch[n], int rounds, int block)
{
    int iter, bi, bj, u, v;

    if (n <= 0 || rounds <= 0) {
        return;
    }
    if (block <= 0) {
        block = 16;
    }

    for (iter = 0; iter < rounds; ++iter) {
        int changed = 0;

        for (v = 0; v < n;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - v));
            vint32m1_t vd = __riscv_vle32_v_i32m1((const int32_t *)&dist[v], vl);
            __riscv_vse32_v_i32m1((int32_t *)&scratch[v], vd, vl);
            v += (int)vl;
        }

        for (bi = 0; bi < n; bi += block) {
            int u_end = bi + block;
            if (u_end > n) {
                u_end = n;
            }

            for (bj = 0; bj < n; bj += block) {
                int v_end = bj + block;
                if (v_end > n) {
                    v_end = n;
                }

                for (u = bi; u < u_end; ++u) {
                    int du = dist[u];
                    if (du < 0) {
                        continue;
                    }

                    int vv = bj;
                    while (vv < v_end) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(v_end - vv));
                        vint32m1_t vw = __riscv_vle32_v_i32m1((const int32_t *)&mat[u][vv], vl);
                        vint32m1_t vcand = __riscv_vadd_vx_i32m1(vw, (int32_t)du, vl);

                        vbool32_t mpos = __riscv_vmsgt_vx_i32m1_b32(vw, 0, vl);
                        vint32m1_t vs = __riscv_vle32_v_i32m1((const int32_t *)&scratch[vv], vl);
                        vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vs, 0, vl);
                        vbool32_t mlt = __riscv_vmslt_vv_i32m1_b32(vcand, vs, vl);
                        vbool32_t mneed = __riscv_vmor_mm_b32(mneg, mlt, vl);
                        vbool32_t mupdate = __riscv_vmand_mm_b32(mpos, mneed, vl);

                        if (__riscv_vcpop_m_b32(mupdate, vl) != 0) {
                            changed = 1;
                        }
                        __riscv_vse32_v_i32m1_m(mupdate, (int32_t *)&scratch[vv], vcand, vl);

                        vv += (int)vl;
                    }
                }
            }
        }

        for (v = 0; v < n;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - v));
            vint32m1_t vs = __riscv_vle32_v_i32m1((const int32_t *)&scratch[v], vl);
            __riscv_vse32_v_i32m1((int32_t *)&dist[v], vs, vl);
            v += (int)vl;
        }

        if (!changed) {
            break;
        }
    }
}

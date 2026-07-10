/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2910
 * Dataset record id: teacher::codenet_6b7edf627e525b68_variant_a::grounded_direct_v1
 * sample_id: codenet_6b7edf627e525b68_variant_a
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
int fuse_edges_to_score_matrix(const int *src, const int *dst, const int *w, int edge_count, int vertex_count, int *adj, int *row_score)
{
    int i, j;
    int total_score = 0;

    for (i = 0; i < vertex_count; ++i) {
        int base = i * vertex_count;
        row_score[i] = 0;
        for (j = 0; j < vertex_count; ++j) {
            adj[base + j] = 0;
        }
    }

    for (i = 0; i < edge_count; ++i) {
        int u = src[i];
        int v = dst[i];
        if (u >= 0 && u < vertex_count && v >= 0 && v < vertex_count) {
            int idx = u * vertex_count + v;
            int delta = 1;
            if (w != 0) {
                delta = w[i];
            }
            if (delta > 0) {
                adj[idx] += delta;
            } else if (adj[idx] > 0) {
                adj[idx] -= 1;
            }
        }
    }

    for (i = 0; i < vertex_count; ++i) {
        int base = i * vertex_count;
        int local = 0;
        for (j = 0; j < vertex_count; j += 2) {
            int a = adj[base + j];
            if (a > 0) {
                local += a;
            }
            if (j + 1 < vertex_count) {
                int b = adj[base + j + 1];
                if (b > 1) {
                    local += b - 1;
                }
            }
        }
        row_score[i] = local;
        total_score += local;
    }

    return total_score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int fuse_edges_to_score_matrix(const int *src, const int *dst, const int *w, int edge_count, int vertex_count, int *adj, int *row_score)
{
    int i, j;
    int total_score = 0;

    for (i = 0; i < vertex_count; ++i) {
        int base = i * vertex_count;
        row_score[i] = 0;
        for (j = 0; j < vertex_count; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(vertex_count - j));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(adj + base + j, vz, vl);
            j += (int)vl;
        }
    }

    for (i = 0; i < edge_count; ++i) {
        int u = src[i];
        int v = dst[i];
        if (u >= 0 && u < vertex_count && v >= 0 && v < vertex_count) {
            int idx = u * vertex_count + v;
            int delta = 1;
            if (w != 0) {
                delta = w[i];
            }
            if (delta > 0) {
                adj[idx] += delta;
            } else if (adj[idx] > 0) {
                adj[idx] -= 1;
            }
        }
    }

    for (i = 0; i < vertex_count; ++i) {
        int base = i * vertex_count;
        int local = 0;

        int pairs = vertex_count / 2;
        if (pairs > 0) {
            size_t vlmax = __riscv_vsetvl_e32m1((size_t)pairs);
            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

            for (int pidx = 0; pidx < pairs; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(pairs - pidx));
                const int32_t *basep = (const int32_t *)(adj + base + 2 * pidx);
                vint32m1x2_t vpair = __riscv_vlseg2e32_v_i32m1x2(basep, vl);

                vint32m1_t va = vpair.__val[0];
                vint32m1_t vb = vpair.__val[1];

                vint32m1_t vpos_a = __riscv_vmax_vx_i32m1(va, 0, vl);
                vint32m1_t vb_m1 = __riscv_vsub_vx_i32m1(vb, 1, vl);
                vint32m1_t vpos_bm1 = __riscv_vmax_vx_i32m1(vb_m1, 0, vl);

                vint32m1_t vsum = __riscv_vadd_vv_i32m1(vpos_a, vpos_bm1, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, vsum, vl);

                pidx += (int)vl;
            }

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, 1);
            local = __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax));
        }

        if ((vertex_count & 1) != 0) {
            int a = adj[base + vertex_count - 1];
            if (a > 0) {
                local += a;
            }
        }
        row_score[i] = local;
        total_score += local;
    }

    return total_score;
}

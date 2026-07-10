/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4163
 * Dataset record id: teacher::codenet_a00e68e238ac53fe_variant_b::grounded_direct_v1
 * sample_id: codenet_a00e68e238ac53fe_variant_b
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
void build_prim_mst_matrix(const int *graph, int *mst, int n, int *parent, int *key, int *used)
{
    int i, j;
    int inf = 0x3f3f3f3f;

    if (n <= 0) {
        return;
    }

    for (i = 0; i < n; ++i) {
        parent[i] = -1;
        key[i] = inf;
        used[i] = 0;
    }
    key[0] = 0;

    for (i = 0; i < n; ++i) {
        int u = -1;
        int best = inf;

        for (j = 0; j < n; ++j) {
            if (!used[j] && key[j] < best) {
                best = key[j];
                u = j;
            }
        }

        if (u < 0) {
            break;
        }

        used[u] = 1;
        {
            const int *row = graph + u * n;
            for (j = 0; j < n; ++j) {
                int w = row[j];
                if (j != u && w > 0 && !used[j] && w < key[j]) {
                    key[j] = w;
                    parent[j] = u;
                }
            }
        }
    }

    for (i = 0; i < n; ++i) {
        int *out_row = mst + i * n;
        for (j = 0; j < n; ++j) {
            out_row[j] = 0;
        }
    }

    for (i = 1; i < n; ++i) {
        int p = parent[i];
        if (p >= 0) {
            int w = graph[p * n + i];
            mst[p * n + i] = w;
            mst[i * n + p] = w;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void build_prim_mst_matrix(const int *graph, int *mst, int n, int *parent, int *key, int *used)
{
    int i, j;
    int inf = 0x3f3f3f3f;

    if (n <= 0) {
        return;
    }

    for (i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t v_parent = __riscv_vmv_v_x_i32m1(-1, vl);
        vint32m1_t v_key = __riscv_vmv_v_x_i32m1(inf, vl);
        vint32m1_t v_used = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(parent + i, v_parent, vl);
        __riscv_vse32_v_i32m1(key + i, v_key, vl);
        __riscv_vse32_v_i32m1(used + i, v_used, vl);
        i += (int)vl;
    }
    key[0] = 0;

    for (i = 0; i < n; ++i) {
        int u = -1;
        int best = inf;

        for (j = 0; j < n; ++j) {
            if (!used[j] && key[j] < best) {
                best = key[j];
                u = j;
            }
        }

        if (u < 0) {
            break;
        }

        used[u] = 1;
        {
            const int *row = graph + u * n;
            for (j = 0; j < n;) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j));

                vint32m1_t wv = __riscv_vle32_v_i32m1((const int32_t *)(row + j), vl);
                vint32m1_t keyv = __riscv_vle32_v_i32m1((const int32_t *)(key + j), vl);
                vint32m1_t usedv = __riscv_vle32_v_i32m1((const int32_t *)(used + j), vl);

                vbool32_t not_used = __riscv_vmseq_vx_i32m1_b32(usedv, 0, vl);
                vbool32_t w_pos = __riscv_vmsgt_vx_i32m1_b32(wv, 0, vl);
                vbool32_t w_lt_key = __riscv_vmslt_vv_i32m1_b32(wv, keyv, vl);

                vbool32_t upd = __riscv_vmand_mm_b32(not_used, w_pos, vl);
                upd = __riscv_vmand_mm_b32(upd, w_lt_key, vl);

                __riscv_vse32_v_i32m1_m(upd, (int32_t *)(key + j), wv, vl);
                __riscv_vse32_v_i32m1_m(upd, (int32_t *)(parent + j), __riscv_vmv_v_x_i32m1(u, vl), vl);

                j += (int)vl;
            }
        }
    }

    for (i = 0; i < n; ++i) {
        int *out_row = mst + i * n;
        int col = 0;
        while (col < n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - col));
            vint32m1_t v_zero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(out_row + col, v_zero, vl);
            col += (int)vl;
        }
    }

    for (i = 1; i < n; ++i) {
        int p = parent[i];
        if (p >= 0) {
            int w = graph[p * n + i];
            mst[p * n + i] = w;
            mst[i * n + p] = w;
        }
    }
}

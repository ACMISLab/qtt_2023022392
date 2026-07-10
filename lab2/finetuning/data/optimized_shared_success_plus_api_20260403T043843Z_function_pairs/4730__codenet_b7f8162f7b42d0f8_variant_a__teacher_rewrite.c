/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4730
 * Dataset record id: teacher::codenet_b7f8162f7b42d0f8_variant_a::grounded_direct_v1
 * sample_id: codenet_b7f8162f7b42d0f8_variant_a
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
int minplus_strided_sweep(const int *mat, int n, int source, int *dist, int max_passes, int row_stride)
{
    const int INF = 0x3f3f3f3f;
    int total_updates = 0;

    if (mat == 0 || dist == 0 || n <= 0 || source < 0 || source >= n) {
        return 0;
    }
    if (row_stride <= 0) {
        row_stride = 1;
    }
    if (max_passes <= 0) {
        max_passes = n;
    }

    for (int i = 0; i < n; ++i) {
        dist[i] = INF;
    }
    dist[source] = 0;

    for (int pass = 0; pass < max_passes; ++pass) {
        int updates_this_pass = 0;
        int offset = pass % row_stride;

        for (int u = offset; u < n; u += row_stride) {
            int du = dist[u];
            if (du == INF) {
                continue;
            }

            const int *row = mat + u * n;
            for (int v = 0; v < n; ++v) {
                int w = row[v];
                if (w <= 0) {
                    continue;
                }

                int cand = du + w;
                if (cand < dist[v]) {
                    dist[v] = cand;
                    ++updates_this_pass;
                }
            }
        }

        total_updates += updates_this_pass;
        if (updates_this_pass == 0) {
            break;
        }
    }

    return total_updates;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int minplus_strided_sweep(const int *mat, int n, int source, int *dist, int max_passes, int row_stride)
{
    const int INF = 0x3f3f3f3f;
    int total_updates = 0;

    if (mat == 0 || dist == 0 || n <= 0 || source < 0 || source >= n) {
        return 0;
    }
    if (row_stride <= 0) {
        row_stride = 1;
    }
    if (max_passes <= 0) {
        max_passes = n;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vinf = __riscv_vmv_v_x_i32m1(INF, vl);
        __riscv_vse32_v_i32m1(dist + i, vinf, vl);
        i += (int)vl;
    }
    dist[source] = 0;

    for (int pass = 0; pass < max_passes; ++pass) {
        int updates_this_pass = 0;
        int offset = pass % row_stride;

        for (int u = offset; u < n; u += row_stride) {
            int du = dist[u];
            if (du == INF) {
                continue;
            }

            const int *row = mat + u * n;
            for (int v = 0; v < n; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(n - v));
                vint32m1_t vw = __riscv_vle32_v_i32m1(row + v, vl);
                vbool32_t mpos = __riscv_vmsgt_vx_i32m1_b32(vw, 0, vl);

                vint32m1_t vdist = __riscv_vle32_v_i32m1(dist + v, vl);
                vint32m1_t vcand = __riscv_vadd_vx_i32m1(vw, du, vl);
                vbool32_t mlt = __riscv_vmslt_vv_i32m1_b32(vcand, vdist, vl);
                vbool32_t mupdate = __riscv_vmand_mm_b32(mpos, mlt, vl);

                __riscv_vse32_v_i32m1_m(mupdate, dist + v, vcand, vl);
                updates_this_pass += (int)__riscv_vcpop_m_b32(mupdate, vl);
                v += (int)vl;
            }
        }

        total_updates += updates_this_pass;
        if (updates_this_pass == 0) {
            break;
        }
    }

    return total_updates;
}

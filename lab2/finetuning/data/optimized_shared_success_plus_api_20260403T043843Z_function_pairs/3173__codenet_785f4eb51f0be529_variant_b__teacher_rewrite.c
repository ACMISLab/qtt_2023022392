/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3173
 * Dataset record id: teacher::codenet_785f4eb51f0be529_variant_b::grounded_direct_v1
 * sample_id: codenet_785f4eb51f0be529_variant_b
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
void relax_cost_matrix_blocked(const int *edge_cost, int *dist, int n, int block_size) {
    if (!edge_cost || !dist || n <= 0) return;
    if (block_size <= 0) block_size = 16;
    if (block_size > n) block_size = n;

    const int INF = 1000000000;

    for (int i = 0; i < n; ++i) {
        int row = i * n;
        for (int j = 0; j < n; ++j) {
            int v = edge_cost[row + j];
            if (i == j && v > 0) v = 0;
            dist[row + j] = v;
        }
    }

    for (int kk = 0; kk < n; kk += block_size) {
        int kend = kk + block_size;
        if (kend > n) kend = n;

        for (int ii = 0; ii < n; ii += block_size) {
            int iend = ii + block_size;
            if (iend > n) iend = n;

            for (int jj = 0; jj < n; jj += block_size) {
                int jend = jj + block_size;
                if (jend > n) jend = n;

                for (int k = kk; k < kend; ++k) {
                    int krow = k * n;
                    for (int i = ii; i < iend; ++i) {
                        int irow = i * n;
                        int dik = dist[irow + k];
                        if (dik >= INF / 2) continue;

                        for (int j = jj; j < jend; ++j) {
                            int dkj = dist[krow + j];
                            if (dkj >= INF / 2) continue;

                            int candidate = dik + dkj;
                            int idx = irow + j;
                            if (candidate < dist[idx]) {
                                dist[idx] = candidate;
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
void relax_cost_matrix_blocked(const int *edge_cost, int *dist, int n, int block_size)
{
    if (!edge_cost || !dist || n <= 0) return;
    if (block_size <= 0) block_size = 16;
    if (block_size > n) block_size = n;

    const int INF = 1000000000;
    const int INF_HALF = INF / 2;

    for (int i = 0; i < n; ++i) {
        int row = i * n;
        int j = 0;
        while (j < n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j));
            vint32m1_t vsrc = __riscv_vle32_v_i32m1((const int32_t *)(edge_cost + row + j), vl);
            __riscv_vse32_v_i32m1((int32_t *)(dist + row + j), vsrc, vl);
            j += (int)vl;
        }
        int d = edge_cost[row + i];
        if (d > 0) dist[row + i] = 0;
    }

    for (int kk = 0; kk < n; kk += block_size) {
        int kend = kk + block_size;
        if (kend > n) kend = n;

        for (int ii = 0; ii < n; ii += block_size) {
            int iend = ii + block_size;
            if (iend > n) iend = n;

            for (int jj = 0; jj < n; jj += block_size) {
                int jend = jj + block_size;
                if (jend > n) jend = n;

                for (int k = kk; k < kend; ++k) {
                    int krow = k * n;
                    for (int i = ii; i < iend; ++i) {
                        int irow = i * n;
                        int dik = dist[irow + k];
                        if (dik >= INF_HALF) continue;

                        int j = jj;
                        while (j < jend) {
                            size_t vl = __riscv_vsetvl_e32m1((size_t)(jend - j));
                            vint32m1_t vkj = __riscv_vle32_v_i32m1((const int32_t *)(dist + krow + j), vl);
                            vint32m1_t vcur = __riscv_vle32_v_i32m1((const int32_t *)(dist + irow + j), vl);
                            vint32m1_t vcand = __riscv_vadd_vx_i32m1(vkj, dik, vl);

                            vbool32_t m_valid = __riscv_vmslt_vx_i32m1_b32(vkj, INF_HALF, vl);
                            vbool32_t m_lt = __riscv_vmslt_vv_i32m1_b32(vcand, vcur, vl);
                            vbool32_t m_update = __riscv_vmand_mm_b32(m_valid, m_lt, vl);
                            vint32m1_t vout = __riscv_vmerge_vvm_i32m1(vcur, vcand, m_update, vl);
                            __riscv_vse32_v_i32m1((int32_t *)(dist + irow + j), vout, vl);
                            j += (int)vl;
                        }
                    }
                }
            }
        }
    }
}

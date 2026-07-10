/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1695
 * Dataset record id: teacher::codenet_3c3bdc2dd32e5329_variant_b::grounded_direct_v1
 * sample_id: codenet_3c3bdc2dd32e5329_variant_b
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
void blocked_floyd_relaxation(const int *weight_matrix, int *distance_matrix, int n, int block_size)
{
    if (weight_matrix == 0 || distance_matrix == 0 || n <= 0) return;
    if (block_size <= 0 || block_size > n) block_size = n;

    const int INF = 1000000000;

    for (int i = 0; i < n; ++i) {
        int row = i * n;
        for (int j = 0; j < n; ++j) {
            int idx = row + j;
            int w = weight_matrix[idx];
            if (i == j) {
                distance_matrix[idx] = 0;
            } else if (w < 0) {
                distance_matrix[idx] = INF;
            } else {
                distance_matrix[idx] = w;
            }
        }
    }

    for (int kk = 0; kk < n; kk += block_size) {
        int kend = kk + block_size;
        if (kend > n) kend = n;

        for (int i = 0; i < n; ++i) {
            int irow = i * n;
            for (int j = 0; j < n; ++j) {
                int best = distance_matrix[irow + j];
                for (int k = kk; k < kend; ++k) {
                    int dik = distance_matrix[irow + k];
                    int dkj = distance_matrix[k * n + j];
                    if (dik >= INF || dkj >= INF) continue;

                    int via = dik + dkj;
                    if (via < best) best = via;
                }
                distance_matrix[irow + j] = best;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void blocked_floyd_relaxation(const int *weight_matrix, int *distance_matrix, int n, int block_size)
{
    if (weight_matrix == 0 || distance_matrix == 0 || n <= 0) return;
    if (block_size <= 0 || block_size > n) block_size = n;

    const int INF = 1000000000;

    for (int i = 0; i < n; ++i) {
        int row = i * n;
        for (int j = 0; j < n; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j));
            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t vcol = __riscv_vadd_vx_u32m1(vid, (uint32_t)j, vl);
            vbool32_t mdiag = __riscv_vmseq_vx_u32m1_b32(vcol, (uint32_t)i, vl);

            vint32m1_t vw = __riscv_vle32_v_i32m1((const int32_t *)(weight_matrix + row + j), vl);
            vint32m1_t vout = vw;
            vint32m1_t vinf = __riscv_vmv_v_x_i32m1(INF, vl);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);

            vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vw, 0, vl);
            vout = __riscv_vmerge_vvm_i32m1(vout, vinf, mneg, vl);
            vout = __riscv_vmerge_vvm_i32m1(vout, vzero, mdiag, vl);

            __riscv_vse32_v_i32m1((int32_t *)(distance_matrix + row + j), vout, vl);
            j += (int)vl;
        }
    }

    for (int kk = 0; kk < n; kk += block_size) {
        int kend = kk + block_size;
        if (kend > n) kend = n;

        for (int i = 0; i < n; ++i) {
            int irow = i * n;

            for (int j = 0; j < n; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j));
                vint32m1_t vbest = __riscv_vle32_v_i32m1((const int32_t *)(distance_matrix + irow + j), vl);
                vint32m1_t vinf = __riscv_vmv_v_x_i32m1(INF, vl);

                for (int k = kk; k < kend; ++k) {
                    int dik = distance_matrix[irow + k];
                    if (dik >= INF) continue;

                    vint32m1_t vdkj = __riscv_vle32_v_i32m1((const int32_t *)(distance_matrix + k * n + j), vl);
                    vbool32_t mok = __riscv_vmslt_vx_i32m1_b32(vdkj, INF, vl);
                    vint32m1_t vvia = __riscv_vadd_vx_i32m1(vdkj, dik, vl);
                    vvia = __riscv_vmerge_vvm_i32m1(vinf, vvia, mok, vl);

                    vint32m1_t vmin_all = __riscv_vmin_vv_i32m1(vbest, vvia, vl);
                    vbest = __riscv_vmerge_vvm_i32m1(vbest, vmin_all, mok, vl);
                }

                __riscv_vse32_v_i32m1((int32_t *)(distance_matrix + irow + j), vbest, vl);
                j += (int)vl;
            }
        }
    }
}

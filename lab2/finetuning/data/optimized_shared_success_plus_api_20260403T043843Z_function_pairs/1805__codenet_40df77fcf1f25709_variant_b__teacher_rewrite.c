/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1805
 * Dataset record id: teacher::codenet_40df77fcf1f25709_variant_b::grounded_direct_v1
 * sample_id: codenet_40df77fcf1f25709_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
 * profile_bucket: mat2d_fp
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
int build_som_u_matrix(const float *weights, int rows, int cols, int features, float *u_matrix) {
    if (!weights || !u_matrix || rows <= 0 || cols <= 0 || features <= 0) {
        return -1;
    }

    const int dr[4] = { -1, 1, 0, 0 };
    const int dc[4] = { 0, 0, -1, 1 };

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            const int center = (r * cols + c) * features;
            float neighbor_sum = 0.0f;
            int neighbor_count = 0;

            for (int n = 0; n < 4; ++n) {
                const int nr = r + dr[n];
                const int nc = c + dc[n];
                if (nr < 0 || nr >= rows || nc < 0 || nc >= cols) {
                    continue;
                }

                const int neigh = (nr * cols + nc) * features;
                float dist2 = 0.0f;

                for (int f = 0; f < features; ++f) {
                    const float diff = weights[center + f] - weights[neigh + f];
                    dist2 += diff * diff;
                }

                neighbor_sum += dist2;
                ++neighbor_count;
            }

            u_matrix[r * cols + c] = (neighbor_count > 0) ? (neighbor_sum / (float)neighbor_count) : 0.0f;
        }
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_som_u_matrix(const float *weights, int rows, int cols, int features, float *u_matrix)
{
    if (!weights || !u_matrix || rows <= 0 || cols <= 0 || features <= 0) {
        return -1;
    }

    const int dr[4] = { -1, 1, 0, 0 };
    const int dc[4] = { 0, 0, -1, 1 };

    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            const int center = (r * cols + c) * features;
            const float *center_w = weights + center;
            float neighbor_sum = 0.0f;
            int neighbor_count = 0;

            for (int n = 0; n < 4; ++n) {
                const int nr = r + dr[n];
                const int nc = c + dc[n];
                if (nr < 0 || nr >= rows || nc < 0 || nc >= cols) {
                    continue;
                }

                const int neigh = (nr * cols + nc) * features;
                const float *neigh_w = weights + neigh;

                vfloat32m1_t vacc = vzero;
                size_t f = 0;
                const size_t fsz = (size_t)features;
                for (; f < fsz; f += vlmax) {
                    size_t rem = fsz - f;
                    vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)rem, vlmax);

                    vfloat32m1_t vcenter = __riscv_vle32_v_f32m1_m(m, center_w + f, vlmax);
                    vfloat32m1_t vneigh = __riscv_vle32_v_f32m1_m(m, neigh_w + f, vlmax);
                    vfloat32m1_t vdiff = __riscv_vfsub_vv_f32m1(vcenter, vneigh, vlmax);
                    vfloat32m1_t vsq = __riscv_vfmul_vv_f32m1(vdiff, vdiff, vlmax);
                    vsq = __riscv_vmerge_vvm_f32m1(vzero, vsq, m, vlmax);
                    vacc = __riscv_vfadd_vv_f32m1(vacc, vsq, vlmax);
                }

                vfloat32m1_t vred = __riscv_vfredosum_vs_f32m1_f32m1(vacc, vzero, vlmax);
                float dist2 = __riscv_vfmv_f_s_f32m1_f32(vred);

                neighbor_sum += dist2;
                ++neighbor_count;
            }

            u_matrix[r * cols + c] = (neighbor_count > 0) ? (neighbor_sum / (float)neighbor_count) : 0.0f;
        }
    }

    return 0;
}

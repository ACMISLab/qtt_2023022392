/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3857
 * Dataset record id: teacher::codenet_939bc4680b1e132f_variant_b::grounded_direct_v1
 * sample_id: codenet_939bc4680b1e132f_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
void update_matrix_pyramid_scalar(float *tree, int rows, int cols, int leaf_node, const float *leaf_matrix) {
    int r, c;
    int plane;

    if (tree == 0 || leaf_matrix == 0 || rows <= 0 || cols <= 0 || leaf_node <= 0) {
        return;
    }

    plane = rows * cols;

    {
        float *dst = tree + leaf_node * plane;
        for (r = 0; r < rows; ++r) {
            int base = r * cols;
            for (c = 0; c < cols; ++c) {
                dst[base + c] = leaf_matrix[base + c];
            }
        }
    }

    for (leaf_node >>= 1; leaf_node > 0; leaf_node >>= 1) {
        float *parent = tree + leaf_node * plane;
        const float *left = tree + (leaf_node << 1) * plane;
        const float *right = tree + ((leaf_node << 1) + 1) * plane;

        for (r = 0; r < rows; ++r) {
            int base = r * cols;
            for (c = 0; c < cols; ++c) {
                float acc = left[base + c] + right[base + c];

                if (r > 0) {
                    int up = (r - 1) * cols + c;
                    acc += 0.125f * (left[up] + right[up]);
                }
                if (r + 1 < rows) {
                    int down = (r + 1) * cols + c;
                    acc += 0.125f * (left[down] + right[down]);
                }

                parent[base + c] = acc;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void update_matrix_pyramid_scalar(float *tree, int rows, int cols, int leaf_node, const float *leaf_matrix)
{
    int r, c;
    int plane;

    if (tree == 0 || leaf_matrix == 0 || rows <= 0 || cols <= 0 || leaf_node <= 0) {
        return;
    }

    plane = rows * cols;
    const float weight = 0.125f;

    {
        float *dst = tree + leaf_node * plane;
        for (r = 0; r < rows; ++r) {
            int base = r * cols;
            c = 0;
            while (c < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vfloat32m1_t vsrc = __riscv_vle32_v_f32m1(leaf_matrix + base + c, vl);
                __riscv_vse32_v_f32m1(dst + base + c, vsrc, vl);
                c += (int)vl;
            }
        }
    }

    for (leaf_node >>= 1; leaf_node > 0; leaf_node >>= 1) {
        float *parent = tree + leaf_node * plane;
        const float *left = tree + (leaf_node << 1) * plane;
        const float *right = tree + ((leaf_node << 1) + 1) * plane;

        for (r = 0; r < rows; ++r) {
            int base = r * cols;
            c = 0;
            while (c < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vfloat32m1_t vlc = __riscv_vle32_v_f32m1(left + base + c, vl);
                vfloat32m1_t vrc = __riscv_vle32_v_f32m1(right + base + c, vl);
                vfloat32m1_t vacc = __riscv_vfadd_vv_f32m1(vlc, vrc, vl);

                if (r > 0) {
                    int up = (r - 1) * cols;
                    vfloat32m1_t vlu = __riscv_vle32_v_f32m1(left + up + c, vl);
                    vfloat32m1_t vru = __riscv_vle32_v_f32m1(right + up + c, vl);
                    vfloat32m1_t vsu = __riscv_vfadd_vv_f32m1(vlu, vru, vl);
                    vacc = __riscv_vfmacc_vf_f32m1(vacc, weight, vsu, vl);
                }

                if (r + 1 < rows) {
                    int down = (r + 1) * cols;
                    vfloat32m1_t vld = __riscv_vle32_v_f32m1(left + down + c, vl);
                    vfloat32m1_t vrd = __riscv_vle32_v_f32m1(right + down + c, vl);
                    vfloat32m1_t vsd = __riscv_vfadd_vv_f32m1(vld, vrd, vl);
                    vacc = __riscv_vfmacc_vf_f32m1(vacc, weight, vsd, vl);
                }

                __riscv_vse32_v_f32m1(parent + base + c, vacc, vl);
                c += (int)vl;
            }
        }
    }
}

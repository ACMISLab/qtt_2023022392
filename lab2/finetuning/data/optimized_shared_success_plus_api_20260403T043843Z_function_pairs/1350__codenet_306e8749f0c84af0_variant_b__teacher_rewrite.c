/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1350
 * Dataset record id: teacher::codenet_306e8749f0c84af0_variant_b::grounded_direct_v1
 * sample_id: codenet_306e8749f0c84af0_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int build_block_min_tree(const int *matrix, int rows, int cols, int block_h, int block_w, int *pooled, int *tree, int tree_size, int leaf_base)
{
    if (matrix == 0 || pooled == 0 || tree == 0 || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0 || tree_size <= 0) {
        return 0;
    }

    int out_rows = rows / block_h;
    int out_cols = cols / block_w;
    int r = 0;

    while (r < out_rows) {
        int c = 0;
        while (c < out_cols) {
            int start_r = r * block_h;
            int start_c = c * block_w;
            int m = matrix[start_r * cols + start_c];

            int br = 0;
            while (br < block_h) {
                int bc = 0;
                while (bc < block_w) {
                    int idx = (start_r + br) * cols + (start_c + bc);
                    int v = matrix[idx];
                    if (v < m) {
                        m = v;
                    }
                    bc++;
                }
                br++;
            }

            int out_idx = r * out_cols + c;
            pooled[out_idx] = m;

            int k = leaf_base + out_idx;
            if (k >= 0 && k < tree_size) {
                tree[k] = m;
                while (k > 0) {
                    int parent = (k - 1) / 2;
                    int left = parent * 2 + 1;
                    int right = left + 1;
                    if (left >= tree_size) {
                        break;
                    }

                    int best = tree[left];
                    if (right < tree_size && tree[right] < best) {
                        best = tree[right];
                    }
                    tree[parent] = best;
                    k = parent;
                }
            }

            c++;
        }
        r++;
    }

    return out_rows * out_cols;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_block_min_tree(const int *matrix, int rows, int cols, int block_h, int block_w, int *pooled, int *tree, int tree_size, int leaf_base)
{
    if (matrix == 0 || pooled == 0 || tree == 0 || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0 || tree_size <= 0) {
        return 0;
    }

    int out_rows = rows / block_h;
    int out_cols = cols / block_w;

    const int32_t *matrix32 = (const int32_t *)matrix;

    int r = 0;
    while (r < out_rows) {
        int c = 0;
        while (c < out_cols) {
            int start_r = r * block_h;
            int start_c = c * block_w;

            int32_t m = matrix32[start_r * cols + start_c];
            size_t vlmax = __riscv_vsetvl_e32m1((size_t)block_w);
            vint32m1_t vminv = __riscv_vmv_v_x_i32m1(m, vlmax);

            int br = 0;
            while (br < block_h) {
                const int32_t *rowp = matrix32 + (start_r + br) * cols + start_c;

                int off = 0;
                while (off < block_w) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(block_w - off));
                    vint32m1_t v = __riscv_vle32_v_i32m1(rowp + off, vl);
                    vminv = __riscv_vmin_vv_i32m1(vminv, v, vl);

                    off += (int)vl;
                }

                br++;
            }

            __riscv_vsetvl_e32m1(vlmax);
            vint32m1_t vseed = __riscv_vmv_v_x_i32m1(m, 1);
            vint32m1_t vred = __riscv_vredmin_vs_i32m1_i32m1(vminv, vseed, vlmax);
            m = __riscv_vmv_x_s_i32m1_i32(vred);

            int out_idx = r * out_cols + c;
            pooled[out_idx] = (int)m;

            int k = leaf_base + out_idx;
            if (k >= 0 && k < tree_size) {
                tree[k] = (int)m;
                while (k > 0) {
                    int parent = (k - 1) / 2;
                    int left = parent * 2 + 1;
                    int right = left + 1;
                    if (left >= tree_size) {
                        break;
                    }

                    int best = tree[left];
                    if (right < tree_size && tree[right] < best) {
                        best = tree[right];
                    }
                    tree[parent] = best;
                    k = parent;
                }
            }

            c++;
        }
        r++;
    }

    return out_rows * out_cols;
}

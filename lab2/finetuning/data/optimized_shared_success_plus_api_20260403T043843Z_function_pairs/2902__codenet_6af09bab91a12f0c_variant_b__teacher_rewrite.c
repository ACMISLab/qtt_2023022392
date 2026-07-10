/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2902
 * Dataset record id: teacher::codenet_6af09bab91a12f0c_variant_b::grounded_direct_v1
 * sample_id: codenet_6af09bab91a12f0c_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
void smooth_components_2d(const float *src, int rows, int cols, int *parent, float *dst, float *region_sum, int *region_cnt) {
    int n = rows * cols;
    int i;
    if (rows <= 0 || cols <= 0) {
        return;
    }

    for (i = 0; i < n; ++i) {
        region_sum[i] = 0.0f;
        region_cnt[i] = 0;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int idx = r * cols + c;
            int root = idx;
            while (parent[root] != root) {
                parent[root] = parent[parent[root]];
                root = parent[root];
            }

            float local_sum = 0.0f;
            int local_cnt = 0;
            for (int nr = r - 1; nr <= r + 1; ++nr) {
                if (nr < 0 || nr >= rows) {
                    continue;
                }
                int base = nr * cols;
                for (int nc = c - 1; nc <= c + 1; ++nc) {
                    if (nc < 0 || nc >= cols) {
                        continue;
                    }
                    local_sum += src[base + nc];
                    ++local_cnt;
                }
            }

            region_sum[root] += local_sum / (float)local_cnt;
            region_cnt[root] += 1;
        }
    }

    for (i = 0; i < n; ++i) {
        if (region_cnt[i] > 0) {
            region_sum[i] /= (float)region_cnt[i];
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int idx = r * cols + c;
            int root = idx;
            while (parent[root] != root) {
                parent[root] = parent[parent[root]];
                root = parent[root];
            }
            dst[idx] = region_sum[root];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void smooth_components_2d(const float *src, int rows, int cols, int *parent, float *dst, float *region_sum, int *region_cnt)
{
    int n = rows * cols;
    int i;
    if (rows <= 0 || cols <= 0) {
        return;
    }

    for (i = 0; i < n; ++i) {
        region_sum[i] = 0.0f;
        region_cnt[i] = 0;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int idx = r * cols + c;
            int root = idx;
            while (parent[root] != root) {
                parent[root] = parent[parent[root]];
                root = parent[root];
            }

            float local_sum = 0.0f;
            int local_cnt = 0;

            int nr0 = (r > 0) ? (r - 1) : r;
            int nr1 = (r + 1 < rows) ? (r + 1) : r;
            int nc0_base = (c > 0) ? (c - 1) : c;
            int nc1_base = (c + 1 < cols) ? (c + 1) : c;
            int width = nc1_base - nc0_base + 1;
            size_t vl = __riscv_vsetvl_e32m1((size_t)width);
            vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vl);

            for (int nr = nr0; nr <= nr1; ++nr) {
                int base = nr * cols;
                vfloat32m1_t vsrc = __riscv_vle32_v_f32m1(src + base + nc0_base, vl);
                vfloat32m1_t vsum = __riscv_vfredosum_vs_f32m1_f32m1(vsrc, vzero, vl);
                local_sum += __riscv_vfmv_f_s_f32m1_f32(vsum);
                local_cnt += width;
            }

            region_sum[root] += local_sum / (float)local_cnt;
            region_cnt[root] += 1;
        }
    }

    for (i = 0; i < n; ++i) {
        if (region_cnt[i] > 0) {
            region_sum[i] /= (float)region_cnt[i];
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int idx = r * cols + c;
            int root = idx;
            while (parent[root] != root) {
                parent[root] = parent[parent[root]];
                root = parent[root];
            }
            dst[idx] = region_sum[root];
        }
    }
}

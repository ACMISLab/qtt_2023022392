/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0576
 * Dataset record id: teacher::codenet_33bf4e7fa67bd64b_variant_a::whitelist_strict_v1
 * sample_id: codenet_33bf4e7fa67bd64b_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
 * profile_bucket: vec1d_fp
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
int build_reverse_csr_with_scores(
    int num_vertices,
    const int *row_ptr,
    const int *col_idx,
    const float *edge_weight,
    int sample_stride,
    int degree_threshold,
    int *rev_row_ptr,
    int *rev_col_idx,
    float *rev_weight,
    int *work_offset,
    float *vertex_score)
{
    if (num_vertices <= 0 || row_ptr == 0 || col_idx == 0 || rev_row_ptr == 0 ||
        rev_col_idx == 0 || work_offset == 0 || vertex_score == 0) {
        return 0;
    }

    if (sample_stride <= 0) {
        sample_stride = 1;
    }
    if (degree_threshold < 0) {
        degree_threshold = 0;
    }

    for (int v = 0; v <= num_vertices; ++v) {
        rev_row_ptr[v] = 0;
    }
    for (int v = 0; v < num_vertices; ++v) {
        vertex_score[v] = 0.0f;
    }

    for (int src = 0; src < num_vertices; ++src) {
        int begin = row_ptr[src];
        int end = row_ptr[src + 1];
        int out_degree = end - begin;

        for (int e = begin; e < end; ++e) {
            int dst = col_idx[e];
            if (dst < 0 || dst >= num_vertices) {
                continue;
            }

            rev_row_ptr[dst + 1] += 1;

            if (((e - begin) % sample_stride) == 0) {
                float w = edge_weight ? edge_weight[e] : 1.0f;
                if (out_degree >= degree_threshold) {
                    vertex_score[dst] += w;
                } else {
                    vertex_score[dst] -= 0.25f * w;
                }
            }
        }
    }

    for (int v = 1; v <= num_vertices; ++v) {
        rev_row_ptr[v] += rev_row_ptr[v - 1];
    }

    for (int v = 0; v < num_vertices; ++v) {
        work_offset[v] = rev_row_ptr[v];
    }

    for (int src = 0; src < num_vertices; ++src) {
        for (int e = row_ptr[src]; e < row_ptr[src + 1]; ++e) {
            int dst = col_idx[e];
            if (dst < 0 || dst >= num_vertices) {
                continue;
            }

            int pos = work_offset[dst]++;
            rev_col_idx[pos] = src;
            if (rev_weight) {
                rev_weight[pos] = edge_weight ? edge_weight[e] : 1.0f;
            }
        }
    }

    return rev_row_ptr[num_vertices];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_reverse_csr_with_scores(int num_vertices, const int *row_ptr, const int *col_idx, const float *edge_weight, int sample_stride, int degree_threshold, int *rev_row_ptr, int *rev_col_idx, float *rev_weight, int *work_offset, float *vertex_score)
{
    if (num_vertices <= 0 || row_ptr == 0 || col_idx == 0 || rev_row_ptr == 0 ||
        rev_col_idx == 0 || work_offset == 0 || vertex_score == 0) {
        return 0;
    }

    if (sample_stride <= 0) {
        sample_stride = 1;
    }
    if (degree_threshold < 0) {
        degree_threshold = 0;
    }

    for (int v = 0; v <= num_vertices; ++v) {
        rev_row_ptr[v] = 0;
    }

    {
const float z256[256] = {0.0f};
        int i = 0;
        while (i < num_vertices) {
            size_t avl = (size_t)(num_vertices - i);
            if (avl > (size_t)256) avl = (size_t)256;
            size_t vl = __riscv_vsetvl_e32m1(avl);
            vfloat32m1_t vz = __riscv_vle32_v_f32m1(z256, vl);
            __riscv_vse32_v_f32m1(vertex_score + i, vz, vl);
            i += (int)vl;
        }
    }

    for (int src = 0; src < num_vertices; ++src) {
        int begin = row_ptr[src];
        int end = row_ptr[src + 1];
        int out_degree = end - begin;

        for (int e = begin; e < end; ++e) {
            int dst = col_idx[e];
            if (dst < 0 || dst >= num_vertices) {
                continue;
            }

            rev_row_ptr[dst + 1] += 1;

            if (((e - begin) % sample_stride) == 0) {
                float w = edge_weight ? edge_weight[e] : 1.0f;
                if (out_degree >= degree_threshold) {
                    vertex_score[dst] += w;
                } else {
                    vertex_score[dst] -= 0.25f * w;
                }
            }
        }
    }

    {
        int carry = rev_row_ptr[0];
        int v = 1;
        while (v <= num_vertices) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(num_vertices + 1 - v));
            vint32m1_t x = __riscv_vle32_v_i32m1(rev_row_ptr + v, vl);

            for (size_t offset = 1; offset < vl; offset <<= 1) {
                vint32m1_t shifted = __riscv_vslideup_vx_i32m1(__riscv_vmv_v_x_i32m1(0, vl), x, offset, vl);
                x = __riscv_vadd_vv_i32m1(x, shifted, vl);
            }

            x = __riscv_vadd_vx_i32m1(x, carry, vl);
            __riscv_vse32_v_i32m1(rev_row_ptr + v, x, vl);

            carry = rev_row_ptr[v + (int)vl - 1];
            v += (int)vl;
        }
    }

    for (int v = 0; v < num_vertices; ++v) {
        work_offset[v] = rev_row_ptr[v];
    }

    for (int src = 0; src < num_vertices; ++src) {
        for (int e = row_ptr[src]; e < row_ptr[src + 1]; ++e) {
            int dst = col_idx[e];
            if (dst < 0 || dst >= num_vertices) {
                continue;
            }

            int pos = work_offset[dst]++;
            rev_col_idx[pos] = src;
            if (rev_weight) {
                rev_weight[pos] = edge_weight ? edge_weight[e] : 1.0f;
            }
        }
    }

    return rev_row_ptr[num_vertices];
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5384
 * Dataset record id: teacher::codenet_d62c0a0843f5bbc0_variant_b::grounded_direct_v1
 * sample_id: codenet_d62c0a0843f5bbc0_variant_b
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
void gather_window_energy_from_linear_indices(const float *matrix, int rows, int cols, const int *indices, int index_count, int radius, float *out) {
    if (!matrix || !indices || !out || rows <= 0 || cols <= 0 || index_count <= 0 || radius < 0) {
        return;
    }

    int total = rows * cols;

    for (int q = 0; q < index_count; ++q) {
        int target = indices[q];
        if (target < 0 || target >= total) {
            out[q] = 0.0f;
            continue;
        }

        const float *cursor = matrix;
        for (int step = 0; step < target; ++step) {
            cursor = cursor + 1;
        }

        int center_r = target / cols;
        int center_c = target % cols;

        float acc = *cursor;
        int weight_sum = 1;

        int r0 = center_r - radius;
        int r1 = center_r + radius;
        int c0 = center_c - radius;
        int c1 = center_c + radius;

        for (int r = r0; r <= r1; ++r) {
            if (r < 0 || r >= rows) {
                continue;
            }

            const float *row_ptr = matrix + r * cols;

            for (int c = c0; c <= c1; ++c) {
                if (c < 0 || c >= cols) {
                    continue;
                }
                if (r == center_r && c == center_c) {
                    continue;
                }

                int dr = r - center_r;
                if (dr < 0) {
                    dr = -dr;
                }
                int dc = c - center_c;
                if (dc < 0) {
                    dc = -dc;
                }

                int chebyshev = (dr > dc) ? dr : dc;
                int w = radius + 1 - chebyshev;
                if (w <= 0) {
                    continue;
                }

                acc += row_ptr[c] * (float)w;
                weight_sum += w;
            }
        }

        out[q] = acc / (float)weight_sum;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void gather_window_energy_from_linear_indices(const float *matrix, int rows, int cols, const int *indices, int index_count, int radius, float *out)
{
    if (!matrix || !indices || !out || rows <= 0 || cols <= 0 || index_count <= 0 || radius < 0) {
        return;
    }

    int total = rows * cols;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    const vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

    for (int q = 0; q < index_count; ++q) {
        int target = indices[q];
        if (target < 0 || target >= total) {
            out[q] = 0.0f;
            continue;
        }

        int center_r = target / cols;
        int center_c = target % cols;

        float acc = matrix[target];
        int weight_sum = 1;

        int r0 = center_r - radius;
        int r1 = center_r + radius;
        int c0 = center_c - radius;
        int c1 = center_c + radius;

        if (r0 < 0) {
            r0 = 0;
        }
        if (r1 >= rows) {
            r1 = rows - 1;
        }
        if (c0 < 0) {
            c0 = 0;
        }
        if (c1 >= cols) {
            c1 = cols - 1;
        }

        for (int r = r0; r <= r1; ++r) {
            int dr = r - center_r;
            if (dr < 0) {
                dr = -dr;
            }

            const float *row_ptr = matrix + r * cols;

            int inner_lo = center_c - dr;
            int inner_hi = center_c + dr;
            if (inner_lo < c0) {
                inner_lo = c0;
            }
            if (inner_hi > c1) {
                inner_hi = c1;
            }

            int base_w = radius + 1 - dr;

            for (int c = c0; c < inner_lo; ++c) {
                int dc = center_c - c;
                int w = radius + 1 - dc;
                acc += row_ptr[c] * (float)w;
                weight_sum += w;
            }

            int seg0_lo = inner_lo;
            int seg0_hi = inner_hi;
            int seg1_lo = 1;
            int seg1_hi = 0;

            if (r == center_r && seg0_lo <= center_c && center_c <= seg0_hi) {
                seg1_lo = center_c + 1;
                seg1_hi = seg0_hi;
                seg0_hi = center_c - 1;
            }

            for (int part = 0; part < 2; ++part) {
                int seg_lo = (part == 0) ? seg0_lo : seg1_lo;
                int seg_hi = (part == 0) ? seg0_hi : seg1_hi;
                if (seg_lo > seg_hi) {
                    continue;
                }

                int len = seg_hi - seg_lo + 1;
                const float *ptr = row_ptr + seg_lo;
                int remaining = len;

                vfloat32m1_t vacc = vzero;
                while (remaining > 0) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                    vfloat32m1_t v = __riscv_vle32_v_f32m1(ptr, vl);
                    vfloat32m1_t weighted = __riscv_vfmul_vf_f32m1(v, (float)base_w, vl);
                    vacc = __riscv_vfadd_vv_f32m1(vacc, weighted, vl);
                    ptr += vl;
                    remaining -= (int)vl;
                }

                vfloat32m1_t red = __riscv_vfredusum_vs_f32m1_f32m1(vacc, vzero, vlmax);
                acc += __riscv_vfmv_f_s_f32m1_f32(red);
                weight_sum += base_w * len;
            }

            for (int c = inner_hi + 1; c <= c1; ++c) {
                int dc = c - center_c;
                int w = radius + 1 - dc;
                acc += row_ptr[c] * (float)w;
                weight_sum += w;
            }
        }

        out[q] = acc / (float)weight_sum;
    }
}

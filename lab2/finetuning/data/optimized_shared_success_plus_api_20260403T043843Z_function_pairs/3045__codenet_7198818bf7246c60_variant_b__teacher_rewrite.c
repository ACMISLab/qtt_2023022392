/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3045
 * Dataset record id: teacher::codenet_7198818bf7246c60_variant_b::grounded_direct_v1
 * sample_id: codenet_7198818bf7246c60_variant_b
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
int weighted_ring_accumulate(const int *matrix, int rows, int cols, int radius, int *out) {
    int r, c;

    if (matrix == 0 || out == 0 || rows <= 0 || cols <= 0 || radius < 0) {
        return -1;
    }
    if (out == matrix) {
        return -2;
    }

    for (r = 0; r < rows; ++r) {
        for (c = 0; c < cols; ++c) {
            int top_space = r;
            int bottom_space = rows - 1 - r;
            int left_space = c;
            int right_space = cols - 1 - c;
            int max_ring = top_space < bottom_space ? top_space : bottom_space;
            int side_limit = left_space < right_space ? left_space : right_space;
            long long weighted_sum = 0;
            long long weight_total = 0;

            if (side_limit < max_ring) {
                max_ring = side_limit;
            }
            if (max_ring > radius) {
                max_ring = radius;
            }

            for (int ring = max_ring; ring >= 0; --ring) {
                int r0 = r - ring;
                int r1 = r + ring;
                int c0 = c - ring;
                int c1 = c + ring;
                int weight = ring + 1;
                const int *top_row = matrix + r0 * cols;

                for (int cc = c0; cc <= c1; ++cc) {
                    weighted_sum += (long long)top_row[cc] * weight;
                    weight_total += weight;
                }

                if (r1 != r0) {
                    const int *bottom_row = matrix + r1 * cols;
                    for (int cc = c0; cc <= c1; ++cc) {
                        weighted_sum += (long long)bottom_row[cc] * weight;
                        weight_total += weight;
                    }
                }

                for (int rr = r0 + 1; rr < r1; ++rr) {
                    const int *mid_row = matrix + rr * cols;
                    weighted_sum += (long long)mid_row[c0] * weight;
                    weight_total += weight;
                    if (c1 != c0) {
                        weighted_sum += (long long)mid_row[c1] * weight;
                        weight_total += weight;
                    }
                }
            }

            out[r * cols + c] = weight_total > 0
                ? (int)(weighted_sum / weight_total)
                : matrix[r * cols + c];
        }
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int weighted_ring_accumulate(const int *matrix, int rows, int cols, int radius, int *out)
{
    if (matrix == 0 || out == 0 || rows <= 0 || cols <= 0 || radius < 0) {
        return -1;
    }
    if (out == matrix) {
        return -2;
    }

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    const ptrdiff_t row_stride_bytes = (ptrdiff_t)cols * (ptrdiff_t)sizeof(int);

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int top_space = r;
            int bottom_space = rows - 1 - r;
            int left_space = c;
            int right_space = cols - 1 - c;
            int max_ring = top_space < bottom_space ? top_space : bottom_space;
            int side_limit = left_space < right_space ? left_space : right_space;
            long long weighted_sum = 0;
            long long weight_total = 0;

            if (side_limit < max_ring) {
                max_ring = side_limit;
            }
            if (max_ring > radius) {
                max_ring = radius;
            }

            for (int ring = max_ring; ring >= 0; --ring) {
                int r0 = r - ring;
                int r1 = r + ring;
                int c0 = c - ring;
                int c1 = c + ring;
                int weight = ring + 1;
                int span = c1 - c0 + 1;

                (void)__riscv_vsetvl_e32m1(vlmax);
                vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

                const int *top_row = matrix + r0 * cols + c0;
                int cc_off = 0;
                while (cc_off < span) {
                    size_t remaining = (size_t)(span - cc_off);
                    size_t chunk = remaining < vlmax ? remaining : vlmax;
                    vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)chunk, vlmax);
                    vint32m1_t v = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(top_row + cc_off), vlmax);
                    vacc = __riscv_vwmacc_vx_i64m2_m(m, vacc, weight, v, vlmax);
                    cc_off += (int)chunk;
                }
                weight_total += (long long)weight * (long long)span;

                if (r1 != r0) {
                    const int *bottom_row = matrix + r1 * cols + c0;
                    cc_off = 0;
                    while (cc_off < span) {
                        size_t remaining = (size_t)(span - cc_off);
                        size_t chunk = remaining < vlmax ? remaining : vlmax;
                        vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)chunk, vlmax);
                        vint32m1_t v = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(bottom_row + cc_off), vlmax);
                        vacc = __riscv_vwmacc_vx_i64m2_m(m, vacc, weight, v, vlmax);
                        cc_off += (int)chunk;
                    }
                    weight_total += (long long)weight * (long long)span;
                }

                const int mid_len = r1 - r0 - 1;
                if (mid_len > 0) {
                    int rr_off = 0;
                    while (rr_off < mid_len) {
                        size_t remaining = (size_t)(mid_len - rr_off);
                        size_t chunk = remaining < vlmax ? remaining : vlmax;
                        vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)chunk, vlmax);
                        const int32_t *base = (const int32_t *)(matrix + (r0 + 1 + rr_off) * cols + c0);
                        vint32m1_t v = __riscv_vlse32_v_i32m1_m(m, base, row_stride_bytes, vlmax);
                        vacc = __riscv_vwmacc_vx_i64m2_m(m, vacc, weight, v, vlmax);
                        rr_off += (int)chunk;
                    }
                    weight_total += (long long)weight * (long long)mid_len;

                    if (c1 != c0) {
                        rr_off = 0;
                        while (rr_off < mid_len) {
                            size_t remaining = (size_t)(mid_len - rr_off);
                            size_t chunk = remaining < vlmax ? remaining : vlmax;
                            vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)chunk, vlmax);
                            const int32_t *base = (const int32_t *)(matrix + (r0 + 1 + rr_off) * cols + c1);
                            vint32m1_t v = __riscv_vlse32_v_i32m1_m(m, base, row_stride_bytes, vlmax);
                            vacc = __riscv_vwmacc_vx_i64m2_m(m, vacc, weight, v, vlmax);
                            rr_off += (int)chunk;
                        }
                        weight_total += (long long)weight * (long long)mid_len;
                    }
                }

                (void)__riscv_vsetvl_e64m2(vlmax);
                const vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, 1);
                const vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero64, vlmax);
                weighted_sum += (long long)__riscv_vmv_x_s_i64m1_i64(vsum);
            }

            out[r * cols + c] = weight_total > 0
                ? (int)(weighted_sum / weight_total)
                : matrix[r * cols + c];
        }
    }

    return 0;
}

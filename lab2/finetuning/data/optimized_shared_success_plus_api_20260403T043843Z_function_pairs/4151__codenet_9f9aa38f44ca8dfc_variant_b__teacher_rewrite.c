/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4151
 * Dataset record id: teacher::codenet_9f9aa38f44ca8dfc_variant_b::grounded_direct_v1
 * sample_id: codenet_9f9aa38f44ca8dfc_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int collect_enclosed_window_scores(const int *grid, int rows, int cols, int stride,
                                   int open_tag, int close_tag,
                                   int *scores, int max_scores)
{
    int count = 0;
    int r = 0;

    while (r < rows) {
        int c = 0;
        while (c < cols) {
            if (grid[r * stride + c] == close_tag) {
                int left = c - 1;
                int core_sum = 0;

                while (left >= 0 && grid[r * stride + left] != open_tag) {
                    int v = grid[r * stride + left];
                    if (v != close_tag) {
                        core_sum += v;
                    }
                    left--;
                }

                if (left >= 0 && count < max_scores) {
                    int start = left + 1;
                    int end = c - 1;
                    int total = core_sum;
                    int rr = r - 1;

                    while (rr <= r + 1) {
                        if (rr >= 0 && rr < rows) {
                            int cc = start - 1;
                            while (cc <= end + 1) {
                                if (cc >= 0 && cc < cols) {
                                    if (!(rr == r && cc >= start && cc <= end)) {
                                        total += grid[rr * stride + cc];
                                    }
                                }
                                cc++;
                            }
                        }
                        rr++;
                    }

                    scores[count] = total;
                    count++;
                }
            }
            c++;
        }
        r++;
    }

    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int collect_enclosed_window_scores(const int *grid, int rows, int cols, int stride, int open_tag, int close_tag, int *scores, int max_scores)
{
    int count = 0;
    for (int r = 0; r < rows; ++r) {
        const int *row_ptr = grid + r * stride;
        for (int c = 0; c < cols; ++c) {
            if (row_ptr[c] != close_tag) {
                continue;
            }

            int left = c - 1;
            while (left >= 0 && row_ptr[left] != open_tag) {
                left--;
            }

            if (left < 0 || count >= max_scores) {
                continue;
            }

            int start = left + 1;
            int end = c - 1;
            int core_sum = 0;
            int core_len = end - start + 1;

            if (core_len > 0) {
                const int *core_ptr = row_ptr + start;
                size_t vlmax = __riscv_vsetvl_e32m1((size_t)core_len);
                vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

                int i = 0;
                while (i < core_len) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(core_len - i));
                    vint32m1_t v = __riscv_vle32_v_i32m1(core_ptr + i, vl);
                    vbool32_t m = __riscv_vmsne_vx_i32m1_b32(v, close_tag, vl);
                    vsum = __riscv_vadd_vv_i32m1_m(m, vsum, v, vl);
                    i += (int)vl;
                }

                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
                vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
                core_sum = __riscv_vmv_x_s_i32m1_i32(vred);
            }

            int total = core_sum;

            for (int rr = r - 1; rr <= r + 1; ++rr) {
                if (rr < 0 || rr >= rows) {
                    continue;
                }

                const int *rr_ptr = grid + rr * stride;

                if (rr == r) {
                    int cc = start - 1;
                    if (cc >= 0 && cc < cols) {
                        total += rr_ptr[cc];
                    }
                    cc = end + 1;
                    if (cc >= 0 && cc < cols) {
                        total += rr_ptr[cc];
                    }
                } else {
                    int seg_l = start - 1;
                    int seg_r = end + 1;
                    if (seg_l < 0) seg_l = 0;
                    if (seg_r >= cols) seg_r = cols - 1;

                    int len = seg_r - seg_l + 1;
                    if (len > 0) {
                        const int *seg_ptr = rr_ptr + seg_l;
                        size_t vlmax = __riscv_vsetvl_e32m1((size_t)len);
                        vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

                        int i = 0;
                        while (i < len) {
                            size_t vl = __riscv_vsetvl_e32m1((size_t)(len - i));
                            vint32m1_t v = __riscv_vle32_v_i32m1(seg_ptr + i, vl);
                            vsum = __riscv_vadd_vv_i32m1(vsum, v, vl);
                            i += (int)vl;
                        }

                        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
                        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
                        total += __riscv_vmv_x_s_i32m1_i32(vred);
                    }
                }
            }

            scores[count] = total;
            count++;
        }
    }

    return count;
}

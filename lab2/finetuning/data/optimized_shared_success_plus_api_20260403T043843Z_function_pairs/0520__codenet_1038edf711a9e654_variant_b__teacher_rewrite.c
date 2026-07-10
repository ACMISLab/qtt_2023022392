/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0520
 * Dataset record id: teacher::codenet_1038edf711a9e654_variant_b::grounded_direct_v1
 * sample_id: codenet_1038edf711a9e654_variant_b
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
int build_transition_neighborhood(const unsigned char *s, int n, int hist[16][16], int neighborhood[16][16]) {
    int r, c;
    int pair_count = 0;

    for (r = 0; r < 16; ++r) {
        for (c = 0; c < 16; ++c) {
            hist[r][c] = 0;
            neighborhood[r][c] = 0;
        }
    }

    if (s == 0 || n < 2) {
        return 0;
    }

    for (int i = 0; i + 1 < n; ++i) {
        int row = s[i] & 15;
        int col = s[i + 1] & 15;
        hist[row][col] += 1;
        pair_count += 1;
    }

    for (int br = 0; br < 16; br += 4) {
        for (int bc = 0; bc < 16; bc += 4) {
            for (r = br; r < br + 4; ++r) {
                for (c = bc; c < bc + 4; ++c) {
                    int sum = 0;
                    for (int dr = -1; dr <= 1; ++dr) {
                        int rr = r + dr;
                        if (rr < 0 || rr >= 16) {
                            continue;
                        }
                        for (int dc = -1; dc <= 1; ++dc) {
                            int cc = c + dc;
                            if (cc < 0 || cc >= 16) {
                                continue;
                            }
                            sum += hist[rr][cc];
                        }
                    }
                    neighborhood[r][c] = sum;
                }
            }
        }
    }

    return pair_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_transition_neighborhood(const unsigned char *s, int n, int hist[16][16], int neighborhood[16][16])
{
    {
        int *hist_ptr = &hist[0][0];
        int *nb_ptr = &neighborhood[0][0];
        size_t remaining = 16u * 16u;
        size_t idx = 0;

        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1(remaining);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(hist_ptr + idx, vzero, vl);
            __riscv_vse32_v_i32m1(nb_ptr + idx, vzero, vl);
            idx += vl;
            remaining -= vl;
        }
    }

    if (s == 0 || n < 2) {
        return 0;
    }

    int pair_count = n - 1;
    for (int i = 0; i + 1 < n; ++i) {
        int row = s[i] & 15;
        int col = s[i + 1] & 15;
        hist[row][col] += 1;
    }

    for (int r = 0; r < 16; ++r) {
        int sum_left = 0;
        for (int dr = -1; dr <= 1; ++dr) {
            int rr = r + dr;
            if (rr < 0 || rr >= 16) {
                continue;
            }
            sum_left += hist[rr][0];
            sum_left += hist[rr][1];
        }
        neighborhood[r][0] = sum_left;

        int c = 1;
        while (c < 15) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(15 - c));
            vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);

            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= 16) {
                    continue;
                }

                vint32m1_t vleft = __riscv_vle32_v_i32m1(&hist[rr][c - 1], vl);
                vint32m1_t vcenter = __riscv_vle32_v_i32m1(&hist[rr][c], vl);
                vint32m1_t vright = __riscv_vle32_v_i32m1(&hist[rr][c + 1], vl);

                vint32m1_t vrow = __riscv_vadd_vv_i32m1(vleft, vcenter, vl);
                vrow = __riscv_vadd_vv_i32m1(vrow, vright, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vrow, vl);
            }

            __riscv_vse32_v_i32m1(&neighborhood[r][c], vsum, vl);
            c += (int)vl;
        }

        int sum_right = 0;
        for (int dr = -1; dr <= 1; ++dr) {
            int rr = r + dr;
            if (rr < 0 || rr >= 16) {
                continue;
            }
            sum_right += hist[rr][14];
            sum_right += hist[rr][15];
        }
        neighborhood[r][15] = sum_right;
    }

    return pair_count;
}

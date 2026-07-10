/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5348
 * Dataset record id: teacher::codenet_d4a6cc4c073167ff_variant_b::grounded_direct_v1
 * sample_id: codenet_d4a6cc4c073167ff_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int accumulate_prime_neighborhood_blocks(const int *matrix, int rows, int cols, int in_stride, int *out, int out_stride)
{
    int total_score = 0;

    for (int br = 0; br < rows; br += 2) {
        for (int bc = 0; bc < cols; bc += 2) {
            for (int r = br; r < br + 2 && r < rows; ++r) {
                for (int c = bc; c < bc + 2 && c < cols; ++c) {
                    int cell_score = 0;

                    for (int dr = -1; dr <= 1; ++dr) {
                        int rr = r + dr;
                        if (rr < 0 || rr >= rows) {
                            continue;
                        }

                        const int *row_ptr = matrix + rr * in_stride;
                        for (int dc = -1; dc <= 1; ++dc) {
                            int cc = c + dc;
                            if (cc < 0 || cc >= cols) {
                                continue;
                            }

                            int v = row_ptr[cc];
                            int is_prime = 1;

                            if (v < 2) {
                                is_prime = 0;
                            } else if (v > 2 && (v % 2) == 0) {
                                is_prime = 0;
                            } else {
                                for (int d = 3; d <= v / d; d += 2) {
                                    if ((v % d) == 0) {
                                        is_prime = 0;
                                        break;
                                    }
                                }
                            }

                            if (is_prime) {
                                cell_score += (dr == 0 && dc == 0) ? 3 : 1;
                            }
                        }
                    }

                    out[r * out_stride + c] = cell_score;
                    total_score += cell_score;
                }
            }
        }
    }

    return total_score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_prime_neighborhood_blocks(const int *matrix, int rows, int cols, int in_stride, int *out, int out_stride)
{
    int total_score = 0;

    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    size_t vl = __riscv_vsetvl_e32m1((size_t)((cols > 2) ? (cols - 2) : 1));
    vint32m1_t vtotal = __riscv_vmv_v_x_i32m1(0, vl);

    int prev_buf[cols];
    int curr_buf[cols];
    int next_buf[cols];
    int *prev = prev_buf;
    int *curr = curr_buf;
    int *next = next_buf;

    for (int c = 0; c < cols; ++c) {
        prev[c] = 0;
    }

    {
        const int *src = matrix;
        for (int c = 0; c < cols; ++c) {
            int v = src[c];
            int is_prime = 1;

            if (v < 2) {
                is_prime = 0;
            } else if (v > 2 && (v % 2) == 0) {
                is_prime = 0;
            } else {
                for (int d = 3; d <= v / d; d += 2) {
                    if ((v % d) == 0) {
                        is_prime = 0;
                        break;
                    }
                }
            }

            curr[c] = is_prime;
        }
    }

    if (rows > 1) {
        const int *src = matrix + in_stride;
        for (int c = 0; c < cols; ++c) {
            int v = src[c];
            int is_prime = 1;

            if (v < 2) {
                is_prime = 0;
            } else if (v > 2 && (v % 2) == 0) {
                is_prime = 0;
            } else {
                for (int d = 3; d <= v / d; d += 2) {
                    if ((v % d) == 0) {
                        is_prime = 0;
                        break;
                    }
                }
            }

            next[c] = is_prime;
        }
    } else {
        for (int c = 0; c < cols; ++c) {
            next[c] = 0;
        }
    }

    for (int r = 0; r < rows; ++r) {
        int *out_row = out + r * out_stride;

        {
            int left_score = 0;
            int left_end = (cols > 1) ? 1 : 0;
            for (int dr = -1; dr <= 1; ++dr) {
                const int *prow = (dr == -1) ? prev : ((dr == 0) ? curr : next);
                for (int cc = 0; cc <= left_end; ++cc) {
                    if (prow[cc]) {
                        left_score += (dr == 0 && cc == 0) ? 3 : 1;
                    }
                }
            }
            out_row[0] = left_score;
            total_score += left_score;
        }

        int c = 1;
        for (; c + (int)vl <= cols - 1; c += (int)vl) {
            vint32m1_t p_l = __riscv_vle32_v_i32m1(prev + c - 1, vl);
            vint32m1_t p_m = __riscv_vle32_v_i32m1(prev + c, vl);
            vint32m1_t p_r = __riscv_vle32_v_i32m1(prev + c + 1, vl);
            vint32m1_t c_l = __riscv_vle32_v_i32m1(curr + c - 1, vl);
            vint32m1_t c_m = __riscv_vle32_v_i32m1(curr + c, vl);
            vint32m1_t c_r = __riscv_vle32_v_i32m1(curr + c + 1, vl);
            vint32m1_t n_l = __riscv_vle32_v_i32m1(next + c - 1, vl);
            vint32m1_t n_m = __riscv_vle32_v_i32m1(next + c, vl);
            vint32m1_t n_r = __riscv_vle32_v_i32m1(next + c + 1, vl);

            vint32m1_t sum = __riscv_vadd_vv_i32m1(p_l, p_m, vl);
            sum = __riscv_vadd_vv_i32m1(sum, p_r, vl);
            sum = __riscv_vadd_vv_i32m1(sum, c_l, vl);
            sum = __riscv_vadd_vv_i32m1(sum, c_m, vl);
            sum = __riscv_vadd_vv_i32m1(sum, c_r, vl);
            sum = __riscv_vadd_vv_i32m1(sum, n_l, vl);
            sum = __riscv_vadd_vv_i32m1(sum, n_m, vl);
            sum = __riscv_vadd_vv_i32m1(sum, n_r, vl);

            vint32m1_t center_bonus = __riscv_vadd_vv_i32m1(c_m, c_m, vl);
            vint32m1_t score_v = __riscv_vadd_vv_i32m1(sum, center_bonus, vl);

            __riscv_vse32_v_i32m1(out_row + c, score_v, vl);
            vtotal = __riscv_vadd_vv_i32m1(vtotal, score_v, vl);
        }

        for (; c + 1 < cols; ++c) {
            int score = prev[c - 1] + prev[c] + prev[c + 1] + curr[c - 1] + curr[c] + curr[c + 1] + next[c - 1] +
                        next[c] + next[c + 1] + 2 * curr[c];
            out_row[c] = score;
            total_score += score;
        }

        if (cols > 1) {
            int c_last = cols - 1;
            int right_score = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                const int *prow = (dr == -1) ? prev : ((dr == 0) ? curr : next);
                for (int cc = c_last - 1; cc <= c_last; ++cc) {
                    if (prow[cc]) {
                        right_score += (dr == 0 && cc == c_last) ? 3 : 1;
                    }
                }
            }
            out_row[c_last] = right_score;
            total_score += right_score;
        }

        if (r + 1 < rows) {
            int *tmp = prev;
            prev = curr;
            curr = next;
            next = tmp;

            int rr = r + 2;
            if (rr < rows) {
                const int *src = matrix + rr * in_stride;
                for (int c = 0; c < cols; ++c) {
                    int v = src[c];
                    int is_prime = 1;

                    if (v < 2) {
                        is_prime = 0;
                    } else if (v > 2 && (v % 2) == 0) {
                        is_prime = 0;
                    } else {
                        for (int d = 3; d <= v / d; d += 2) {
                            if ((v % d) == 0) {
                                is_prime = 0;
                                break;
                            }
                        }
                    }

                    next[c] = is_prime;
                }
            } else {
                for (int c = 0; c < cols; ++c) {
                    next[c] = 0;
                }
            }
        }
    }

    {
        vint32m1_t zero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t reduced = __riscv_vredsum_vs_i32m1_i32m1(vtotal, zero, vl);
        int lane_sum[1];
        __riscv_vse32_v_i32m1(lane_sum, reduced, 1);
        total_score += lane_sum[0];
    }

    return total_score;
}

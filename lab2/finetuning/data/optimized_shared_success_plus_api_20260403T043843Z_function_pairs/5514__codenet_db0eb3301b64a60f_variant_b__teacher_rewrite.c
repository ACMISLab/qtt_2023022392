/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5514
 * Dataset record id: teacher::codenet_db0eb3301b64a60f_variant_b::grounded_direct_v1
 * sample_id: codenet_db0eb3301b64a60f_variant_b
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
int prime_neighborhood_accumulate(const int *grid, int rows, int cols, int *score) {
    if (!grid || !score || rows <= 0 || cols <= 0) {
        return 0;
    }

    int total = 0;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int local = 0;

            for (int dr = -1; dr <= 1; ++dr) {
                int nr = r + dr;
                if (nr < 0 || nr >= rows) {
                    continue;
                }

                for (int dc = -1; dc <= 1; ++dc) {
                    int nc = c + dc;
                    if (nc < 0 || nc >= cols) {
                        continue;
                    }

                    long long v = (long long)grid[nr * cols + nc];
                    if (v < 0) {
                        v = -v;
                    }
                    if (v < 2) {
                        continue;
                    }

                    int is_composite = 0;
                    for (long long d = 2; d * d <= v; ++d) {
                        if (v % d == 0) {
                            is_composite = 1;
                            break;
                        }
                    }

                    if (!is_composite) {
                        local += 1;
                    }
                }
            }

            score[r * cols + c] = local;
            total += local;
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int prime_neighborhood_accumulate(const int *grid, int rows, int cols, int *score)
{
    if (!grid || !score || rows <= 0 || cols <= 0) {
        return 0;
    }

    int total = 0;
    int prev_flags[cols];
    int curr_flags[cols];
    int next_flags[cols];
    int *prev = prev_flags;
    int *curr = curr_flags;
    int *next = next_flags;

    for (int c = 0; c < cols; ++c) {
        prev[c] = 0;
    }

    for (int c = 0; c < cols; ++c) {
        long long v = (long long)grid[c];
        if (v < 0) {
            v = -v;
        }
        int is_prime = 1;
        if (v < 2) {
            is_prime = 0;
        } else {
            for (long long d = 2; d * d <= v; ++d) {
                if (v % d == 0) {
                    is_prime = 0;
                    break;
                }
            }
        }
        curr[c] = is_prime;
    }

    if (rows > 1) {
        const int *row1 = grid + cols;
        for (int c = 0; c < cols; ++c) {
            long long v = (long long)row1[c];
            if (v < 0) {
                v = -v;
            }
            int is_prime = 1;
            if (v < 2) {
                is_prime = 0;
            } else {
                for (long long d = 2; d * d <= v; ++d) {
                    if (v % d == 0) {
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
        int *score_row = score + r * cols;

        int left = curr[0];
        if (cols > 1) {
            left += curr[1];
        }
        if (r > 0) {
            left += prev[0];
            if (cols > 1) {
                left += prev[1];
            }
        }
        if (r + 1 < rows) {
            left += next[0];
            if (cols > 1) {
                left += next[1];
            }
        }
        score_row[0] = left;
        total += left;

        if (cols > 2) {
            const size_t vlmax = __riscv_vsetvl_e32m1((size_t)(cols - 2));
            vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);
            int c = 1;
            while (c < cols - 1) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));
                vint32m1_t sum = __riscv_vmv_v_x_i32m1(0, vl);
                vint32m1_t v;

                if (r > 0) {
                    v = __riscv_vle32_v_i32m1(prev + c - 1, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, v, vl);
                    v = __riscv_vle32_v_i32m1(prev + c, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, v, vl);
                    v = __riscv_vle32_v_i32m1(prev + c + 1, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, v, vl);
                }

                v = __riscv_vle32_v_i32m1(curr + c - 1, vl);
                sum = __riscv_vadd_vv_i32m1(sum, v, vl);
                v = __riscv_vle32_v_i32m1(curr + c, vl);
                sum = __riscv_vadd_vv_i32m1(sum, v, vl);
                v = __riscv_vle32_v_i32m1(curr + c + 1, vl);
                sum = __riscv_vadd_vv_i32m1(sum, v, vl);

                if (r + 1 < rows) {
                    v = __riscv_vle32_v_i32m1(next + c - 1, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, v, vl);
                    v = __riscv_vle32_v_i32m1(next + c, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, v, vl);
                    v = __riscv_vle32_v_i32m1(next + c + 1, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, v, vl);
                }

                __riscv_vse32_v_i32m1(score_row + c, sum, vl);

                const vint64m2_t sum64 = __riscv_vsext_vf2_i64m2(sum, vl);
                vacc = __riscv_vadd_vv_i64m2(vacc, sum64, vl);

                c += (int)vl;
            }

            const vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, 1);
            const vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero64, vlmax);
            total += (int)__riscv_vmv_x_s_i64m1_i64(vsum);
        }

        if (cols > 1) {
            int last = cols - 1;
            int right = curr[last] + curr[last - 1];
            if (r > 0) {
                right += prev[last] + prev[last - 1];
            }
            if (r + 1 < rows) {
                right += next[last] + next[last - 1];
            }
            score_row[last] = right;
            total += right;
        }

        if (r + 1 < rows) {
            int *tmp = prev;
            prev = curr;
            curr = next;
            next = tmp;

            if (r + 2 < rows) {
                const int *src = grid + (r + 2) * cols;
                for (int c = 0; c < cols; ++c) {
                    long long v = (long long)src[c];
                    if (v < 0) {
                        v = -v;
                    }
                    int is_prime = 1;
                    if (v < 2) {
                        is_prime = 0;
                    } else {
                        for (long long d = 2; d * d <= v; ++d) {
                            if (v % d == 0) {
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

    return total;
}

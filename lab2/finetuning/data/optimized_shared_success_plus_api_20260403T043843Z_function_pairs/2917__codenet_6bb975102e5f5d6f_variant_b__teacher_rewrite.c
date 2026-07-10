/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2917
 * Dataset record id: teacher::codenet_6bb975102e5f5d6f_variant_b::grounded_direct_v1
 * sample_id: codenet_6bb975102e5f5d6f_variant_b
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
long long evolve_debt_grid(int rows, int cols, int years, const long long *initial, long long *state, long long *workspace) {
    if (rows <= 0 || cols <= 0 || years < 0 || initial == 0 || state == 0 || workspace == 0) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            state[r * cols + c] = initial[r * cols + c];
        }
    }

    long long *curr = state;
    long long *next = workspace;

    for (int y = 0; y < years; ++y) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                long long neighborhood_sum = 0;
                int neighborhood_count = 0;

                for (int rr = r - 1; rr <= r + 1; ++rr) {
                    for (int cc = c - 1; cc <= c + 1; ++cc) {
                        if (rr >= 0 && rr < rows && cc >= 0 && cc < cols) {
                            neighborhood_sum += curr[rr * cols + cc];
                            neighborhood_count += 1;
                        }
                    }
                }

                int idx = r * cols + c;
                long long local_avg = neighborhood_sum / neighborhood_count;
                long long blended = (curr[idx] * 3 + local_avg) / 4;
                long long grown = blended + blended / 20;

                if (grown < 0) {
                    grown = 0;
                }

                long long rem = grown % 1000;
                if (rem != 0) {
                    grown += 1000 - rem;
                }

                next[idx] = grown;
            }
        }

        long long *tmp = curr;
        curr = next;
        next = tmp;
    }

    if (curr != state) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                state[r * cols + c] = curr[r * cols + c];
            }
        }
    }

    long long total = 0;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            total += state[r * cols + c];
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long evolve_debt_grid(int rows, int cols, int years, const long long *initial, long long *state, long long *workspace) {
    if (rows <= 0 || cols <= 0 || years < 0 || initial == 0 || state == 0 || workspace == 0) {
        return 0;
    }

    int total_cells = rows * cols;
    for (int i = 0; i < total_cells;) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(total_cells - i));
        vint64m1_t v = __riscv_vle64_v_i64m1((const __INT64_TYPE__ *)(initial + i), vl);
        __riscv_vse64_v_i64m1((__INT64_TYPE__ *)(state + i), v, vl);
        i += (int)vl;
    }

    long long *curr = state;
    long long *next = workspace;

    for (int y = 0; y < years; ++y) {
        for (int r = 0; r < rows; ++r) {
            if (r == 0 || r == rows - 1 || cols <= 2) {
                for (int c = 0; c < cols; ++c) {
                    long long neighborhood_sum = 0;
                    int neighborhood_count = 0;
                    for (int rr = r - 1; rr <= r + 1; ++rr) {
                        for (int cc = c - 1; cc <= c + 1; ++cc) {
                            if (rr >= 0 && rr < rows && cc >= 0 && cc < cols) {
                                neighborhood_sum += curr[rr * cols + cc];
                                neighborhood_count += 1;
                            }
                        }
                    }
                    int idx = r * cols + c;
                    long long local_avg = neighborhood_sum / neighborhood_count;
                    long long blended = (curr[idx] * 3 + local_avg) / 4;
                    long long grown = blended + blended / 20;
                    if (grown < 0) {
                        grown = 0;
                    }
                    long long rem = grown % 1000;
                    if (rem != 0) {
                        grown += 1000 - rem;
                    }
                    next[idx] = grown;
                }
                continue;
            }

            {
                int c = 0;
                long long neighborhood_sum = 0;
                int neighborhood_count = 0;
                for (int rr = r - 1; rr <= r + 1; ++rr) {
                    for (int cc = c - 1; cc <= c + 1; ++cc) {
                        if (rr >= 0 && rr < rows && cc >= 0 && cc < cols) {
                            neighborhood_sum += curr[rr * cols + cc];
                            neighborhood_count += 1;
                        }
                    }
                }
                int idx = r * cols + c;
                long long local_avg = neighborhood_sum / neighborhood_count;
                long long blended = (curr[idx] * 3 + local_avg) / 4;
                long long grown = blended + blended / 20;
                if (grown < 0) {
                    grown = 0;
                }
                long long rem = grown % 1000;
                if (rem != 0) {
                    grown += 1000 - rem;
                }
                next[idx] = grown;
            }

            int c = 1;
            while (c < cols - 1) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)((cols - 1) - c));

                const long long *up = curr + (r - 1) * cols + c;
                const long long *md = curr + r * cols + c;
                const long long *dn = curr + (r + 1) * cols + c;

                vint64m1_t up_l = __riscv_vle64_v_i64m1((const __INT64_TYPE__ *)(up - 1), vl);
                vint64m1_t up_c = __riscv_vle64_v_i64m1((const __INT64_TYPE__ *)up, vl);
                vint64m1_t up_r = __riscv_vle64_v_i64m1((const __INT64_TYPE__ *)(up + 1), vl);
                vint64m1_t md_l = __riscv_vle64_v_i64m1((const __INT64_TYPE__ *)(md - 1), vl);
                vint64m1_t md_c = __riscv_vle64_v_i64m1((const __INT64_TYPE__ *)md, vl);
                vint64m1_t md_r = __riscv_vle64_v_i64m1((const __INT64_TYPE__ *)(md + 1), vl);
                vint64m1_t dn_l = __riscv_vle64_v_i64m1((const __INT64_TYPE__ *)(dn - 1), vl);
                vint64m1_t dn_c = __riscv_vle64_v_i64m1((const __INT64_TYPE__ *)dn, vl);
                vint64m1_t dn_r = __riscv_vle64_v_i64m1((const __INT64_TYPE__ *)(dn + 1), vl);

                vint64m1_t sum = __riscv_vadd_vv_i64m1(up_l, up_c, vl);
                sum = __riscv_vadd_vv_i64m1(sum, up_r, vl);
                sum = __riscv_vadd_vv_i64m1(sum, md_l, vl);
                sum = __riscv_vadd_vv_i64m1(sum, md_c, vl);
                sum = __riscv_vadd_vv_i64m1(sum, md_r, vl);
                sum = __riscv_vadd_vv_i64m1(sum, dn_l, vl);
                sum = __riscv_vadd_vv_i64m1(sum, dn_c, vl);
                sum = __riscv_vadd_vv_i64m1(sum, dn_r, vl);

                vint64m1_t local_avg = __riscv_vdiv_vx_i64m1(sum, 9, vl);
                vint64m1_t cur3 = __riscv_vmul_vx_i64m1(md_c, 3, vl);
                vint64m1_t blended_num = __riscv_vadd_vv_i64m1(cur3, local_avg, vl);
                vint64m1_t blended = __riscv_vdiv_vx_i64m1(blended_num, 4, vl);
                vint64m1_t grown = __riscv_vadd_vv_i64m1(blended, __riscv_vdiv_vx_i64m1(blended, 20, vl), vl);
                grown = __riscv_vmax_vx_i64m1(grown, 0, vl);

                vint64m1_t q = __riscv_vdiv_vx_i64m1(__riscv_vadd_vx_i64m1(grown, 999, vl), 1000, vl);
                grown = __riscv_vmul_vx_i64m1(q, 1000, vl);

                __riscv_vse64_v_i64m1((__INT64_TYPE__ *)(next + r * cols + c), grown, vl);

                c += (int)vl;
            }

            {
                int c_right = cols - 1;
                long long neighborhood_sum = 0;
                int neighborhood_count = 0;
                for (int rr = r - 1; rr <= r + 1; ++rr) {
                    for (int cc = c_right - 1; cc <= c_right + 1; ++cc) {
                        if (rr >= 0 && rr < rows && cc >= 0 && cc < cols) {
                            neighborhood_sum += curr[rr * cols + cc];
                            neighborhood_count += 1;
                        }
                    }
                }
                int idx = r * cols + c_right;
                long long local_avg = neighborhood_sum / neighborhood_count;
                long long blended = (curr[idx] * 3 + local_avg) / 4;
                long long grown = blended + blended / 20;
                if (grown < 0) {
                    grown = 0;
                }
                long long rem = grown % 1000;
                if (rem != 0) {
                    grown += 1000 - rem;
                }
                next[idx] = grown;
            }
        }

        long long *tmp = curr;
        curr = next;
        next = tmp;
    }

    if (curr != state) {
        for (int i = 0; i < total_cells;) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(total_cells - i));
            vint64m1_t v = __riscv_vle64_v_i64m1((const __INT64_TYPE__ *)(curr + i), vl);
            __riscv_vse64_v_i64m1((__INT64_TYPE__ *)(state + i), v, vl);
            i += (int)vl;
        }
    }

    long long total = 0;
    if (total_cells > 0) {
        int i = 0;
        size_t vl = __riscv_vsetvl_e64m1((size_t)total_cells);
        const size_t vlmax = vl;
        vint64m1_t vacc = __riscv_vmv_v_x_i64m1(0, vlmax);

        while (i < total_cells) {
            vl = __riscv_vsetvl_e64m1((size_t)(total_cells - i));
            vint64m1_t v = __riscv_vle64_v_i64m1((const __INT64_TYPE__ *)(state + i), vl);
            vacc = __riscv_vadd_vv_i64m1(vacc, v, vl);
            i += (int)vl;
        }

        vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vlmax);
        vint64m1_t vred = __riscv_vredsum_vs_i64m1_i64m1(vacc, vzero, vlmax);
        int64_t red0 = 0;
        __riscv_vse64_v_i64m1(&red0, vred, 1);
        total = (long long)red0;
    }

    return total;
}

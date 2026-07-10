/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6713
 * Dataset record id: teacher::codenet_319d4d552dbb9aa5_variant_b::grounded_direct_v1
 * sample_id: codenet_319d4d552dbb9aa5_variant_b
 * split: val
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
int detect_matrix_walk_cycle(const int *mat, int rows, int cols, int start_r, int start_c, int max_steps, long long *neighborhood_sum)
{
    if (!mat || !neighborhood_sum || rows <= 0 || cols <= 0 || max_steps <= 0) {
        return -1;
    }
    if (start_r < 0 || start_r >= rows || start_c < 0 || start_c >= cols) {
        return -1;
    }

    int slow = start_r * cols + start_c;
    int fast = slow;
    int steps = 0;
    long long acc = 0;

    while (steps < max_steps) {
        int sr = slow / cols;
        int sc = slow - sr * cols;
        int next_sr = sr;
        int next_sc = sc;
        int best_s = mat[slow];

        if (sr > 0) {
            int v = mat[(sr - 1) * cols + sc];
            if (v < best_s) {
                best_s = v;
                next_sr = sr - 1;
                next_sc = sc;
            }
        }
        if (sc + 1 < cols) {
            int v = mat[sr * cols + (sc + 1)];
            if (v < best_s) {
                best_s = v;
                next_sr = sr;
                next_sc = sc + 1;
            }
        }
        if (sr + 1 < rows) {
            int v = mat[(sr + 1) * cols + sc];
            if (v < best_s) {
                best_s = v;
                next_sr = sr + 1;
                next_sc = sc;
            }
        }
        if (sc > 0) {
            int v = mat[sr * cols + (sc - 1)];
            if (v < best_s) {
                best_s = v;
                next_sr = sr;
                next_sc = sc - 1;
            }
        }

        if (next_sr == sr && next_sc == sc) {
            break;
        }
        slow = next_sr * cols + next_sc;

        {
            int cr = slow / cols;
            int cc = slow - cr * cols;
            int rr = cr - 1;
            while (rr <= cr + 1) {
                int c2 = cc - 1;
                while (c2 <= cc + 1) {
                    if (rr >= 0 && rr < rows && c2 >= 0 && c2 < cols) {
                        acc += mat[rr * cols + c2];
                    }
                    c2++;
                }
                rr++;
            }
        }

        {
            int hop = 0;
            while (hop < 2) {
                int fr = fast / cols;
                int fc = fast - fr * cols;
                int next_fr = fr;
                int next_fc = fc;
                int best_f = mat[fast];

                if (fr > 0) {
                    int v = mat[(fr - 1) * cols + fc];
                    if (v < best_f) {
                        best_f = v;
                        next_fr = fr - 1;
                        next_fc = fc;
                    }
                }
                if (fc + 1 < cols) {
                    int v = mat[fr * cols + (fc + 1)];
                    if (v < best_f) {
                        best_f = v;
                        next_fr = fr;
                        next_fc = fc + 1;
                    }
                }
                if (fr + 1 < rows) {
                    int v = mat[(fr + 1) * cols + fc];
                    if (v < best_f) {
                        best_f = v;
                        next_fr = fr + 1;
                        next_fc = fc;
                    }
                }
                if (fc > 0) {
                    int v = mat[fr * cols + (fc - 1)];
                    if (v < best_f) {
                        best_f = v;
                        next_fr = fr;
                        next_fc = fc - 1;
                    }
                }

                if (next_fr == fr && next_fc == fc) {
                    *neighborhood_sum = acc;
                    return 0;
                }

                fast = next_fr * cols + next_fc;
                hop++;
            }
        }

        if (slow == fast) {
            *neighborhood_sum = acc;
            return 1;
        }

        steps++;
    }

    *neighborhood_sum = acc;
    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int detect_matrix_walk_cycle(const int *mat, int rows, int cols, int start_r, int start_c, int max_steps, long long *neighborhood_sum)
{
    if (!mat || !neighborhood_sum || rows <= 0 || cols <= 0 || max_steps <= 0) {
        return -1;
    }
    if (start_r < 0 || start_r >= rows || start_c < 0 || start_c >= cols) {
        return -1;
    }

    int slow = start_r * cols + start_c;
    int fast = slow;
    int steps = 0;
    long long acc = 0;

    while (steps < max_steps) {
        int sr = slow / cols;
        int sc = slow - sr * cols;
        int next_sr = sr;
        int next_sc = sc;
        int best_s = mat[slow];

        if (sr > 0) {
            int v = mat[(sr - 1) * cols + sc];
            if (v < best_s) {
                best_s = v;
                next_sr = sr - 1;
                next_sc = sc;
            }
        }
        if (sc + 1 < cols) {
            int v = mat[sr * cols + (sc + 1)];
            if (v < best_s) {
                best_s = v;
                next_sr = sr;
                next_sc = sc + 1;
            }
        }
        if (sr + 1 < rows) {
            int v = mat[(sr + 1) * cols + sc];
            if (v < best_s) {
                best_s = v;
                next_sr = sr + 1;
                next_sc = sc;
            }
        }
        if (sc > 0) {
            int v = mat[sr * cols + (sc - 1)];
            if (v < best_s) {
                best_s = v;
                next_sr = sr;
                next_sc = sc - 1;
            }
        }

        if (next_sr == sr && next_sc == sc) {
            break;
        }
        slow = next_sr * cols + next_sc;

        {
            int cr = slow / cols;
            int cc = slow - cr * cols;

            int r0 = cr - 1;
            int r1 = cr + 1;
            if (r0 < 0) r0 = 0;
            if (r1 >= rows) r1 = rows - 1;

            int c0 = cc - 1;
            int c1 = cc + 1;
            if (c0 < 0) c0 = 0;
            if (c1 >= cols) c1 = cols - 1;

            int k = c1 - c0 + 1;
            if (k > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)k);
                vint64m2_t vacc = __riscv_vmv_v_x_i64m2((int64_t)0, vl);

                for (int rr = r0; rr <= r1; ++rr) {
                    int base = rr * cols + c0;
                    vint32m1_t v32 = __riscv_vle32_v_i32m1((const int32_t *)(mat + base), vl);
                    vint64m2_t v64 = __riscv_vwadd_vx_i64m2(v32, 0, vl);
                    vacc = __riscv_vadd_vv_i64m2(vacc, v64, vl);
                }

                vint64m1_t z = __riscv_vmv_v_x_i64m1((int64_t)0, (size_t)1);
                vint64m1_t s = __riscv_vredsum_vs_i64m2_i64m1(vacc, z, vl);
                int64_t out = 0;
                __riscv_vse64_v_i64m1(&out, s, (size_t)1);
                acc += (long long)out;
            }
        }

        {
            int hop = 0;
            while (hop < 2) {
                int fr = fast / cols;
                int fc = fast - fr * cols;
                int next_fr = fr;
                int next_fc = fc;
                int best_f = mat[fast];

                if (fr > 0) {
                    int v = mat[(fr - 1) * cols + fc];
                    if (v < best_f) {
                        best_f = v;
                        next_fr = fr - 1;
                        next_fc = fc;
                    }
                }
                if (fc + 1 < cols) {
                    int v = mat[fr * cols + (fc + 1)];
                    if (v < best_f) {
                        best_f = v;
                        next_fr = fr;
                        next_fc = fc + 1;
                    }
                }
                if (fr + 1 < rows) {
                    int v = mat[(fr + 1) * cols + fc];
                    if (v < best_f) {
                        best_f = v;
                        next_fr = fr + 1;
                        next_fc = fc;
                    }
                }
                if (fc > 0) {
                    int v = mat[fr * cols + (fc - 1)];
                    if (v < best_f) {
                        best_f = v;
                        next_fr = fr;
                        next_fc = fc - 1;
                    }
                }

                if (next_fr == fr && next_fc == fc) {
                    *neighborhood_sum = acc;
                    return 0;
                }

                fast = next_fr * cols + next_fc;
                hop++;
            }
        }

        if (slow == fast) {
            *neighborhood_sum = acc;
            return 1;
        }

        steps++;
    }

    *neighborhood_sum = acc;
    return 0;
}

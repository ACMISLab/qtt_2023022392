/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3768
 * Dataset record id: teacher::codenet_90cc76ee69a655cd_variant_b::grounded_direct_v1
 * sample_id: codenet_90cc76ee69a655cd_variant_b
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
void build_region_rule_scores(const float *grid, int rows, int cols,
                              const int *state_pos, int state_count,
                              const int *rule_pairs, int rule_count,
                              int wrapper_flag,
                              float *state_scores, float *rule_scores) {
    if (!wrapper_flag) {
        for (int i = 0; i < state_count; ++i) {
            int r = state_pos[2 * i];
            int c = state_pos[2 * i + 1];
            float sum = 0.0f;

            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                int base = rr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    sum += grid[base + cc];
                }
            }

            state_scores[i] = sum;
        }
    } else {
        for (int i = 0; i < state_count; ++i) {
            state_scores[i] = 0.0f;
        }
    }

    for (int i = 0; i < rule_count; ++i) {
        int a = rule_pairs[2 * i];
        int b = rule_pairs[2 * i + 1];
        float sa = 0.0f;
        float sb = 0.0f;
        float block_avg = 0.0f;

        if (a >= 0 && a < state_count) {
            sa = state_scores[a];
        }
        if (b >= 0 && b < state_count) {
            sb = state_scores[b];
        }

        if (a >= 0 && a < state_count && b >= 0 && b < state_count) {
            int ar = state_pos[2 * a];
            int ac = state_pos[2 * a + 1];
            int br = state_pos[2 * b];
            int bc = state_pos[2 * b + 1];
            int r0 = ar < br ? ar : br;
            int r1 = ar > br ? ar : br;
            int c0 = ac < bc ? ac : bc;
            int c1 = ac > bc ? ac : bc;
            int cnt = 0;

            for (int r = r0; r <= r1; ++r) {
                if (r < 0 || r >= rows) {
                    continue;
                }
                int base = r * cols;
                for (int c = c0; c <= c1; ++c) {
                    if (c < 0 || c >= cols) {
                        continue;
                    }
                    block_avg += grid[base + c];
                    ++cnt;
                }
            }

            if (cnt > 0) {
                block_avg /= (float)cnt;
            }
        }

        rule_scores[i] = 0.65f * sa + 0.25f * sb + 0.10f * block_avg;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void build_region_rule_scores(const float *grid, int rows, int cols, const int *state_pos, int state_count, const int *rule_pairs, int rule_count, int wrapper_flag, float *state_scores, float *rule_scores)
{
    if (!wrapper_flag) {
        for (int i = 0; i < state_count; ++i) {
            int r = state_pos[2 * i];
            int c = state_pos[2 * i + 1];
            float sum = 0.0f;

            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                int base = rr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    sum += grid[base + cc];
                }
            }

            state_scores[i] = sum;
        }
    } else {
        int i = 0;
        while (i < state_count) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(state_count - i));
            vfloat32m1_t vz = __riscv_vfmv_v_f_f32m1(0.0f, vl);
            __riscv_vse32_v_f32m1(state_scores + i, vz, vl);
            i += (int)vl;
        }
    }

    for (int i = 0; i < rule_count; ++i) {
        int a = rule_pairs[2 * i];
        int b = rule_pairs[2 * i + 1];
        float sa = 0.0f;
        float sb = 0.0f;
        float block_avg = 0.0f;

        if (a >= 0 && a < state_count) {
            sa = state_scores[a];
        }
        if (b >= 0 && b < state_count) {
            sb = state_scores[b];
        }

        if (a >= 0 && a < state_count && b >= 0 && b < state_count) {
            int ar = state_pos[2 * a];
            int ac = state_pos[2 * a + 1];
            int br = state_pos[2 * b];
            int bc = state_pos[2 * b + 1];
            int r0 = ar < br ? ar : br;
            int r1 = ar > br ? ar : br;
            int c0 = ac < bc ? ac : bc;
            int c1 = ac > bc ? ac : bc;
            int r_start = r0 < 0 ? 0 : r0;
            int r_end = r1 >= rows ? (rows - 1) : r1;
            int c_start = c0 < 0 ? 0 : c0;
            int c_end = c1 >= cols ? (cols - 1) : c1;

            if (r_start <= r_end && c_start <= c_end) {
                int len = c_end - c_start + 1;
                int row_count = r_end - r_start + 1;
                int cnt = row_count * len;

                size_t vlmax = __riscv_vsetvl_e32m1((size_t)len);
                vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

                for (int r = r_start; r <= r_end; ++r) {
                    const float *row_ptr = grid + (r * cols + c_start);
                    int remaining = len;
                    while (remaining > 0) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                        vfloat32m1_t v = __riscv_vle32_v_f32m1(row_ptr, vl);
                        vacc = __riscv_vfadd_vv_f32m1(vacc, v, vl);
                        row_ptr += (int)vl;
                        remaining -= (int)vl;
                    }
                }

                size_t one_vl = __riscv_vsetvl_e32m1(1);
                vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, one_vl);
                vfloat32m1_t vred = __riscv_vfredusum_vs_f32m1_f32m1(vacc, vzero, vlmax);
                float sum_buf[1];
                __riscv_vse32_v_f32m1(sum_buf, vred, one_vl);

                if (cnt > 0) {
                    block_avg = sum_buf[0] / (float)cnt;
                }
            }
        }

        rule_scores[i] = 0.65f * sa + 0.25f * sb + 0.10f * block_avg;
    }
}

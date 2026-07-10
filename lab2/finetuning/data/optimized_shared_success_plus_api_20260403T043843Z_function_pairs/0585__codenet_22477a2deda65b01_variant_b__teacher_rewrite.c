/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0585
 * Dataset record id: teacher::codenet_22477a2deda65b01_variant_b::minimal_main_loop_v1
 * sample_id: codenet_22477a2deda65b01_variant_b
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
void compute_backward_weighted_stencil(const int *matrix, int rows, int cols, int mod, int *suffix_state, int *out) {
    if (!matrix || !suffix_state || !out || rows <= 0 || cols <= 0 || mod <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        int base = r * cols;
        int tail_idx = base + cols - 1;
        int tail = matrix[tail_idx] % mod;
        if (tail < 0) {
            tail += mod;
        }
        suffix_state[tail_idx] = tail;

        for (int c = cols - 2; c >= 0; --c) {
            int idx = base + c;
            int cur = matrix[idx] % mod;
            if (cur < 0) {
                cur += mod;
            }
            long long scale = (long long)(r + c + 2);
            long long next = (long long)suffix_state[idx + 1];
            suffix_state[idx] = (int)((next * scale + cur) % mod);
        }
    }

    const int block_r = 4;
    const int block_c = 4;
    for (int br = 0; br < rows; br += block_r) {
        int r_end = br + block_r;
        if (r_end > rows) {
            r_end = rows;
        }
        for (int bc = 0; bc < cols; bc += block_c) {
            int c_end = bc + block_c;
            if (c_end > cols) {
                c_end = cols;
            }
            for (int r = br; r < r_end; ++r) {
                int base = r * cols;
                for (int c = bc; c < c_end; ++c) {
                    int idx = base + c;
                    long long acc = suffix_state[idx];
                    if (r > 0) {
                        acc += suffix_state[idx - cols];
                    }
                    if (r + 1 < rows) {
                        acc += suffix_state[idx + cols];
                    }
                    if (c > 0) {
                        acc += suffix_state[idx - 1];
                    }
                    if (c + 1 < cols) {
                        acc += suffix_state[idx + 1];
                    }
                    out[idx] = (int)(acc % mod);
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void compute_backward_weighted_stencil(const int *matrix, int rows, int cols, int mod, int *suffix_state, int *out)
{
    if (!matrix || !suffix_state || !out || rows <= 0 || cols <= 0 || mod <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        int base = r * cols;
        int tail_idx = base + cols - 1;
        int tail = matrix[tail_idx] % mod;
        if (tail < 0) {
            tail += mod;
        }
        suffix_state[tail_idx] = tail;

        for (int c = cols - 2; c >= 0; --c) {
            int idx = base + c;
            int cur = matrix[idx] % mod;
            if (cur < 0) {
                cur += mod;
            }
            long long scale = (long long)(r + c + 2);
            long long next = (long long)suffix_state[idx + 1];
            suffix_state[idx] = (int)((next * scale + cur) % mod);
        }
    }

    const int block_r = 4;
    const int block_c = 4;
    const int max_mod_for_5sum_i32 = 429496730;

    for (int br = 0; br < rows; br += block_r) {
        int r_end = br + block_r;
        if (r_end > rows) {
            r_end = rows;
        }
        for (int bc = 0; bc < cols; bc += block_c) {
            int c_end = bc + block_c;
            if (c_end > cols) {
                c_end = cols;
            }
            for (int r = br; r < r_end; ++r) {
                int base = r * cols;
                int c = bc;
                while (c < c_end) {
                    if (mod <= max_mod_for_5sum_i32 && r > 0 && r + 1 < rows && c > 0) {
                        int max_len = c_end - c;
                        int right_len = (cols - 1) - c;
                        if (right_len < max_len) {
                            max_len = right_len;
                        }
                        if (max_len > 0) {
                            size_t vl = __riscv_vsetvl_e32m1((size_t)max_len);
                            int idx = base + c;

                            vint32m1_t v_center = __riscv_vle32_v_i32m1(suffix_state + idx, vl);
                            vint32m1_t v_up = __riscv_vle32_v_i32m1(suffix_state + idx - cols, vl);
                            vint32m1_t v_down = __riscv_vle32_v_i32m1(suffix_state + idx + cols, vl);
                            vint32m1_t v_left = __riscv_vle32_v_i32m1(suffix_state + idx - 1, vl);
                            vint32m1_t v_right = __riscv_vle32_v_i32m1(suffix_state + idx + 1, vl);

                            vint32m1_t v_sum = __riscv_vadd_vv_i32m1(v_center, v_up, vl);
                            v_sum = __riscv_vadd_vv_i32m1(v_sum, v_down, vl);
                            v_sum = __riscv_vadd_vv_i32m1(v_sum, v_left, vl);
                            v_sum = __riscv_vadd_vv_i32m1(v_sum, v_right, vl);

                            vint32m1_t v_out = __riscv_vrem_vx_i32m1(v_sum, mod, vl);
                            __riscv_vse32_v_i32m1(out + idx, v_out, vl);

                            c += (int)vl;
                            continue;
                        }
                    }

                    int idx = base + c;
                    long long acc = (long long)suffix_state[idx];
                    if (r > 0) {
                        acc += suffix_state[idx - cols];
                    }
                    if (r + 1 < rows) {
                        acc += suffix_state[idx + cols];
                    }
                    if (c > 0) {
                        acc += suffix_state[idx - 1];
                    }
                    if (c + 1 < cols) {
                        acc += suffix_state[idx + 1];
                    }
                    out[idx] = (int)(acc % mod);
                    ++c;
                }
            }
        }
    }
}

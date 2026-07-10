/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6592
 * Dataset record id: teacher::codenet_1d2d6f285ce3bd2d_variant_b::typed_lane_retry_v1
 * sample_id: codenet_1d2d6f285ce3bd2d_variant_b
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
void build_block_prime_activity(int rows, int cols, int max_value, unsigned char *is_prime, int *activity) {
    if (rows <= 0 || cols <= 0 || max_value <= 0 || is_prime == 0 || activity == 0) {
        return;
    }

    for (int i = 0; i < max_value; ++i) {
        is_prime[i] = 1;
    }
    if (max_value > 0) is_prime[0] = 0;
    if (max_value > 1) is_prime[1] = 0;

    for (int p = 2; (long long)p * (long long)p < max_value; ++p) {
        if (is_prime[p]) {
            for (int m = p * p; m < max_value; m += p) {
                is_prime[m] = 0;
            }
        }
    }

    for (int br = 0; br < rows; br += 2) {
        int r_end = br + 2;
        if (r_end > rows) r_end = rows;

        for (int bc = 0; bc < cols; bc += 2) {
            int c_end = bc + 2;
            if (c_end > cols) c_end = cols;

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    int idx = r * cols + c;
                    int acc = 0;

                    for (int nr = r - 1; nr <= r + 1; ++nr) {
                        if (nr < 0 || nr >= rows) continue;
                        for (int nc = c - 1; nc <= c + 1; ++nc) {
                            if (nc < 0 || nc >= cols) continue;
                            int mapped = (nr * cols + nc + idx) % max_value;
                            acc += (int)is_prime[mapped];
                        }
                    }

                    activity[idx] = acc;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void build_block_prime_activity(int rows, int cols, int max_value, unsigned char *is_prime, int *activity)
{
    if (rows <= 0 || cols <= 0 || max_value <= 0 || is_prime == 0 || activity == 0) {
        return;
    }

    size_t nn = (size_t)max_value;
    for (size_t i = 0; i < nn; ) {
        size_t vl = __riscv_vsetvl_e8m1(nn - i);
        vuint8m1_t vone = __riscv_vmv_v_x_u8m1((uint8_t)1, vl);
        __riscv_vse8_v_u8m1((uint8_t *)(is_prime + i), vone, vl);
        i += vl;
    }
    if (max_value > 0) is_prime[0] = 0;
    if (max_value > 1) is_prime[1] = 0;

    for (int p = 2; (long long)p * (long long)p < max_value; ++p) {
        if (is_prime[p]) {
            int m = p * p;
            ptrdiff_t stride = (ptrdiff_t)p;
            while (m < max_value) {
                size_t count = (size_t)((max_value - 1 - m) / p + 1);
                size_t vl = __riscv_vsetvl_e8m1(count);
                vuint8m1_t v0 = __riscv_vmv_v_x_u8m1((uint8_t)0, vl);
                __riscv_vsse8_v_u8m1((uint8_t *)(is_prime + m), stride, v0, vl);
                m += (int)(vl * (size_t)p);
            }
        }
    }

    for (int br = 0; br < rows; br += 2) {
        int r_end = br + 2;
        if (r_end > rows) r_end = rows;

        for (int bc = 0; bc < cols; bc += 2) {
            int c_end = bc + 2;
            if (c_end > cols) c_end = cols;

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    int idx = r * cols + c;
                    int acc = 0;

                    for (int nr = r - 1; nr <= r + 1; ++nr) {
                        if (nr < 0 || nr >= rows) continue;
                        for (int nc = c - 1; nc <= c + 1; ++nc) {
                            if (nc < 0 || nc >= cols) continue;
                            int mapped = (nr * cols + nc + idx) % max_value;
                            acc += (int)is_prime[mapped];
                        }
                    }

                    activity[idx] = acc;
                }
            }
        }
    }
}

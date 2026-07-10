/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5524
 * Dataset record id: teacher::codenet_db89602035ab13bb_variant_b::grounded_direct_v1
 * sample_id: codenet_db89602035ab13bb_variant_b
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
void sieve_neighbor_accumulate(int n, int rows, int cols, unsigned char *active, int *accum) {
    if (!active || !accum || rows <= 0 || cols <= 0 || n <= 0) {
        return;
    }

    int total = rows * cols;
    if (n > total) {
        n = total;
    }

    for (int idx = 0; idx < total; ++idx) {
        accum[idx] = 0;
    }

    if (n > 0) active[0] = 0;
    if (n > 1) active[1] = 0;

    for (int i = 2; i < n; ++i) {
        if (!active[i]) {
            continue;
        }

        int ir = i / cols;
        int ic = i - ir * cols;
        accum[ir * cols + ic] += 1;

        for (int k = i + i; k < n; k += i) {
            active[k] = 0;

            int kr = k / cols;
            int kc = k - kr * cols;
            int center = kr * cols + kc;
            accum[center] += 2;

            int r_begin = (kr > 0) ? (kr - 1) : kr;
            int r_end = (kr + 1 < rows) ? (kr + 1) : kr;
            int c_begin = (kc > 0) ? (kc - 1) : kc;
            int c_end = (kc + 1 < cols) ? (kc + 1) : kc;

            for (int r = r_begin; r <= r_end; ++r) {
                int row_base = r * cols;
                for (int c = c_begin; c <= c_end; ++c) {
                    if (r == kr && c == kc) {
                        continue;
                    }
                    accum[row_base + c] += 1;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sieve_neighbor_accumulate(int n, int rows, int cols, unsigned char *active, int *accum)
{
    if (!active || !accum || rows <= 0 || cols <= 0 || n <= 0) {
        return;
    }

    int total = rows * cols;
    if (n > total) {
        n = total;
    }

    int idx = 0;
    while (idx < total) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - idx));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(accum + idx, vz, vl);
        idx += (int)vl;
    }

    if (n > 0) {
        active[0] = 0;
    }
    if (n > 1) {
        active[1] = 0;
    }

    for (int i = 2; i < n; ++i) {
        if (!active[i]) {
            continue;
        }

        int ir = i / cols;
        int ic = i - ir * cols;
        accum[ir * cols + ic] += 1;

        for (int k = i + i; k < n; k += i) {
            active[k] = 0;

            int kr = k / cols;
            int kc = k - kr * cols;
            int center = kr * cols + kc;
            accum[center] += 2;

            int r_begin = (kr > 0) ? (kr - 1) : kr;
            int r_end = (kr + 1 < rows) ? (kr + 1) : kr;
            int c_begin = (kc > 0) ? (kc - 1) : kc;
            int c_end = (kc + 1 < cols) ? (kc + 1) : kc;

            for (int r = r_begin; r <= r_end; ++r) {
                int row_base = r * cols;

                if (r == kr) {
                    int left_len = kc - c_begin;
                    if (left_len > 0) {
                        int offset = row_base + c_begin;
                        int remaining = left_len;
                        while (remaining > 0) {
                            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                            vint32m1_t v = __riscv_vle32_v_i32m1(accum + offset, vl);
                            v = __riscv_vadd_vx_i32m1(v, 1, vl);
                            __riscv_vse32_v_i32m1(accum + offset, v, vl);
                            offset += (int)vl;
                            remaining -= (int)vl;
                        }
                    }

                    int right_start = kc + 1;
                    int right_len = c_end - right_start + 1;
                    if (right_len > 0) {
                        int offset = row_base + right_start;
                        int remaining = right_len;
                        while (remaining > 0) {
                            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                            vint32m1_t v = __riscv_vle32_v_i32m1(accum + offset, vl);
                            v = __riscv_vadd_vx_i32m1(v, 1, vl);
                            __riscv_vse32_v_i32m1(accum + offset, v, vl);
                            offset += (int)vl;
                            remaining -= (int)vl;
                        }
                    }
                } else {
                    int offset = row_base + c_begin;
                    int remaining = c_end - c_begin + 1;
                    while (remaining > 0) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                        vint32m1_t v = __riscv_vle32_v_i32m1(accum + offset, vl);
                        v = __riscv_vadd_vx_i32m1(v, 1, vl);
                        __riscv_vse32_v_i32m1(accum + offset, v, vl);
                        offset += (int)vl;
                        remaining -= (int)vl;
                    }
                }
            }
        }
    }
}

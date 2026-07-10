/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3314
 * Dataset record id: teacher::codenet_7dd34a3813d0b2d7_simple_seed::grounded_direct_v1
 * sample_id: codenet_7dd34a3813d0b2d7_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: vec1d_int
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
int clear_far_span_and_score(int n, int *restrict row, int *restrict has_changed) {
    int score = 0;
    int changed = 0;

    for (int x = 0; x < n; ++x) {
        if (row[x] != 0) {
            int stop = 0;
            for (int x2 = x + 1; x2 <= n && !stop; ++x2) {
                int same_value = (x2 != n) && (row[x2] == row[x]);
                if (!same_value) {
                    if (x2 - x > 2) {
                        changed = 1;
                        for (int x3 = x; x3 < x2; ++x3) {
                            score += row[x3];
                            row[x3] = 0;
                        }
                    }
                    stop = 1;
                }
            }
        }
    }

    if (has_changed != 0) {
        *has_changed = changed;
    }
    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int clear_far_span_and_score(int n, int *restrict row, int *restrict has_changed)
{
    int score = 0;
    int changed = 0;

    int x = 0;
    while (x < n) {
        int v = row[x];
        if (v == 0) {
            ++x;
            continue;
        }

        int x2 = x + 1;
        while (x2 < n && row[x2] == v) {
            ++x2;
        }

        int len = x2 - x;
        if (len > 2) {
            changed = 1;

            int remaining = len;
            int32_t *p = (int32_t *)(row + x);

            size_t vlmax = __riscv_vsetvl_e32m1((size_t)remaining);
            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

            while (remaining > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                vint32m1_t vec = __riscv_vle32_v_i32m1(p, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, vec, vl);

                vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vse32_v_i32m1(p, z, vl);

                p += vl;
                remaining -= (int)vl;
            }

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
            vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
            score += __riscv_vmv_x_s_i32m1_i32(red);
        }

        x = x2;
    }

    if (has_changed != 0) {
        *has_changed = changed;
    }
    return score;
}

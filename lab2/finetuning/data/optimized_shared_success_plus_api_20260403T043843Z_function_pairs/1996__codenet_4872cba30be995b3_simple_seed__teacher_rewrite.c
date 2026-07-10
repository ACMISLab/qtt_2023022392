/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1996
 * Dataset record id: teacher::codenet_4872cba30be995b3_simple_seed::grounded_direct_v1
 * sample_id: codenet_4872cba30be995b3_simple_seed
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
int *merge_simple(const int *restrict a1, const int *restrict a2, int *restrict a, int n) {
    int left_n = n / 2;
    int right_n = n - left_n;
    int i1 = 0;
    int i2 = 0;

    for (int i = 0; i < n; ++i) {
        int take_left = (i2 == right_n) || ((i1 != left_n) && (a1[i1] < a2[i2]));
        a[i] = take_left ? a1[i1] : a2[i2];
        i1 += take_left;
        i2 += !take_left;
    }

    return a;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int* merge_simple(const int *restrict a1, const int *restrict a2, int *restrict a, int n)
{
    if (n <= 0) return a;

    int left_n = n / 2;
    int right_n = n - left_n;
    int i1 = 0;
    int i2 = 0;
    int out = 0;

    while (out < n) {
        if (i1 == left_n) {
            int remaining = right_n - i2;
            while (remaining > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(a2 + i2), vl);
                __riscv_vse32_v_i32m1((int32_t *)(a + out), v, vl);
                int step = (int)vl;
                i2 += step;
                out += step;
                remaining -= step;
            }
            break;
        }

        if (i2 == right_n) {
            int remaining = left_n - i1;
            while (remaining > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(a1 + i1), vl);
                __riscv_vse32_v_i32m1((int32_t *)(a + out), v, vl);
                int step = (int)vl;
                i1 += step;
                out += step;
                remaining -= step;
            }
            break;
        }

        if (a1[i1] < a2[i2]) {
            int pivot = a2[i2];
            int run = 0;
            int remaining_run = left_n - i1;
            while (remaining_run > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining_run);
                vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(a1 + i1 + run), vl);
                vbool32_t m_ok = __riscv_vmslt_vx_i32m1_b32(v, pivot, vl);
                vbool32_t m_not = __riscv_vmnot_m_b32(m_ok, vl);
                long first_bad = __riscv_vfirst_m_b32(m_not, vl);
                if (first_bad < 0) {
                    run += (int)vl;
                    remaining_run -= (int)vl;
                } else {
                    run += (int)first_bad;
                    break;
                }
            }

            int remaining = run;
            while (remaining > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(a1 + i1), vl);
                __riscv_vse32_v_i32m1((int32_t *)(a + out), v, vl);
                int step = (int)vl;
                i1 += step;
                out += step;
                remaining -= step;
            }
        } else {
            int pivot = a1[i1];
            int run = 0;
            int remaining_run = right_n - i2;
            while (remaining_run > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining_run);
                vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(a2 + i2 + run), vl);
                vbool32_t m_ok = __riscv_vmsle_vx_i32m1_b32(v, pivot, vl);
                vbool32_t m_not = __riscv_vmnot_m_b32(m_ok, vl);
                long first_bad = __riscv_vfirst_m_b32(m_not, vl);
                if (first_bad < 0) {
                    run += (int)vl;
                    remaining_run -= (int)vl;
                } else {
                    run += (int)first_bad;
                    break;
                }
            }

            int remaining = run;
            while (remaining > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(a2 + i2), vl);
                __riscv_vse32_v_i32m1((int32_t *)(a + out), v, vl);
                int step = (int)vl;
                i2 += step;
                out += step;
                remaining -= step;
            }
        }
    }

    return a;
}

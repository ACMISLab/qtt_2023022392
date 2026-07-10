/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4455
 * Dataset record id: teacher::codenet_abfc82c140d4c44f_simple_seed::grounded_direct_v1
 * sample_id: codenet_abfc82c140d4c44f_simple_seed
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
int simple_seed(int *restrict digitA, int L) {
    for (int i = 0; i < L - 1; ++i) {
        for (int j = i + 1; j < L; ++j) {
            if (digitA[j] < digitA[i]) {
                int t = digitA[i];
                digitA[i] = digitA[j];
                digitA[j] = t;
            }
        }
    }

    int big = 0;
    int small = 0;
    for (int i = 0; i < L; ++i) {
        big = big * 10 + digitA[i];
        small = small * 10 + digitA[L - i - 1];
    }
    return small - big;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(int *restrict digitA, int L)
{
    for (int i = 0; i < L - 1; ++i) {
        const int count = L - i;
        size_t vl = __riscv_vsetvl_e32m1((size_t)count);
        size_t vec_count = (size_t)count - ((size_t)count % vl);

        const int32_t *p = (const int32_t *)(digitA + i);
        vint32m1_t vminv = __riscv_vle32_v_i32m1(p, vl);
        for (size_t idx = vl; idx < vec_count; idx += vl) {
            vint32m1_t v = __riscv_vle32_v_i32m1(p + idx, vl);
            vminv = __riscv_vmin_vv_i32m1(vminv, v, vl);
        }

        vint32m1_t vmax = __riscv_vmv_v_x_i32m1((int32_t)0x7fffffff, vl);
        vint32m1_t vred = __riscv_vredmin_vs_i32m1_i32m1(vminv, vmax, vl);
        int32_t min_val32 = 0;
        __riscv_vse32_v_i32m1(&min_val32, vred, (size_t)1);
        int min_val = (int)min_val32;

        for (size_t idx = vec_count; idx < (size_t)count; ++idx) {
            int v = (int)p[idx];
            if (v < min_val) {
                min_val = v;
            }
        }

        int min_idx = i;
        for (int j = i; j < L; ++j) {
            if (digitA[j] == min_val) {
                min_idx = j;
                break;
            }
        }

        if (min_idx != i) {
            int t = digitA[i];
            digitA[i] = digitA[min_idx];
            digitA[min_idx] = t;
        }
    }

    int big = 0;
    int small = 0;
    for (int i = 0; i < L; ++i) {
        big = big * 10 + digitA[i];
        small = small * 10 + digitA[L - i - 1];
    }
    return small - big;
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3220
 * Dataset record id: teacher::codenet_7a399754df651620_simple_seed::grounded_direct_v1
 * sample_id: codenet_7a399754df651620_simple_seed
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
void simple_seed(int number, int times, int *restrict higi, int *restrict low) {
    int cur = number;
    for (int i = 0; i < times; ++i) {
        int d = cur % 10;
        higi[i] = d;
        low[i] = d;
        cur /= 10;
    }

    for (int i = 0; i < times - 1; ++i) {
        int max_idx = i;
        for (int j = i + 1; j < times; ++j) {
            max_idx = (higi[j] > higi[max_idx]) ? j : max_idx;
        }
        int tmp = higi[i];
        higi[i] = higi[max_idx];
        higi[max_idx] = tmp;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed(int number, int times, int *restrict higi, int *restrict low)
{
    if (times <= 0) return;

    int counts[19];
    for (int k = 0; k < 19; ++k) counts[k] = 0;

    int cur = number;
    int i = 0;
    for (; i < times && cur != 0; ++i) {
        int d = cur % 10;              /* d in [-9, 9] */
        low[i] = d;
        counts[d + 9] += 1;
        cur /= 10;
    }

    if (i < times) {
        int rem = times - i;
        counts[9] += rem; /* remaining digits are zeros */

        for (int idx = i; idx < times; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(times - idx));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(low + idx), vz, vl);
            idx += (int)vl;
        }
    }

    int pos = 0;
    for (int val = 9; val >= -9; --val) {
        int cnt = counts[val + 9];
        while (cnt > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)cnt);
            vint32m1_t vv = __riscv_vmv_v_x_i32m1((int32_t)val, vl);
            __riscv_vse32_v_i32m1((int32_t *)(higi + pos), vv, vl);
            pos += (int)vl;
            cnt -= (int)vl;
        }
    }
}

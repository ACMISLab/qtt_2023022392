/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6944
 * Dataset record id: teacher::codenet_89f7bd0dfb2c36ac_simple_seed::grounded_direct_v1
 * sample_id: codenet_89f7bd0dfb2c36ac_simple_seed
 * split: val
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
void simple_seed(int a, int l, int *restrict s) {
    int i, j;
    for (i = 0; i < l; ++i) {
        int active = (a > 0);
        s[i] = active ? (a % 10) : 0;
        a = active ? (a / 10) : a;
    }
    for (i = 0; i < l; ++i) {
        for (j = i + 1; j < l; ++j) {
            int si = s[i];
            int sj = s[j];
            int swap = (si > sj);
            s[i] = swap ? sj : si;
            s[j] = swap ? si : sj;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed(int a, int l, int *restrict s) {
    if (l <= 0) {
        return;
    }

    int counts[10] = {0};

    for (int i = 0; i < l; ++i) {
        int active = (a > 0);
        int digit = active ? (a % 10) : 0;
        counts[digit] += 1;
        if (active) {
            a /= 10;
        }
    }

    int *out = s;
    for (int digit = 0; digit < 10; ++digit) {
        int cnt = counts[digit];
        while (cnt > 0) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)cnt);
            vint32m8_t v = __riscv_vmv_v_x_i32m8(digit, vl);
            __riscv_vse32_v_i32m8((int32_t *)out, v, vl);
            out += vl;
            cnt -= (int)vl;
        }
    }
}

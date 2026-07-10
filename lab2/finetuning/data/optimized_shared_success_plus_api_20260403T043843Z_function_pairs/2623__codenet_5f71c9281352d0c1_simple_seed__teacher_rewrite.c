/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2623
 * Dataset record id: teacher::codenet_5f71c9281352d0c1_simple_seed::grounded_direct_v1
 * sample_id: codenet_5f71c9281352d0c1_simple_seed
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
int simple_seed_sum(const char *s, int n, const int *a) {
    int sum = 0;
    for (int i = 0; i < n; ++i) {
        if ('a' < s[i] && s[i] < 'z') {
            sum += a[(unsigned char)s[i]];
        } else if (i + 1 < n) {
            sum += (s[i] - '0') * a[(unsigned char)s[i + 1]];
            ++i;
        }
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed_sum(const char *s, int n, const int *a)
{
    int sum = 0;
    int i = 0;

    enum { BLOCK = 256 };
    int32_t contrib[BLOCK];

    while (i < n) {
        int m = 0;

        for (; i < n && m < BLOCK; ++i) {
            char c0 = s[i];
            if ('a' < c0 && c0 < 'z') {
                contrib[m++] = (int32_t)a[(unsigned char)c0];
            } else if (i + 1 < n) {
                char c1 = s[i + 1];
                int prod = ((int)c0 - (int)'0') * a[(unsigned char)c1];
                contrib[m++] = (int32_t)prod;
                ++i;
            }
        }

        if (m > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)m);
            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);

            int j = 0;
            for (; j + (int)vl <= m; j += (int)vl) {
                vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(contrib + j), vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
            }
            for (; j < m; ++j) {
                sum += (int)contrib[j];
            }

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
            sum += (int)__riscv_vmv_x_s_i32m1_i32(vred);
        }
    }

    return sum;
}

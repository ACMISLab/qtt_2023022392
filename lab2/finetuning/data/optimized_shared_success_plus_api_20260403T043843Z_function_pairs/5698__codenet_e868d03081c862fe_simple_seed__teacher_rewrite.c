/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5698
 * Dataset record id: teacher::codenet_e868d03081c862fe_simple_seed::grounded_direct_v1
 * sample_id: codenet_e868d03081c862fe_simple_seed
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
int dec(const char *str, const int *m) {
    int sum = 0;
    int coef = 1;
    for (int i = 0; str[i] != '\0'; ++i) {
        unsigned char c = (unsigned char)str[i];
        if (c >= '2' && c <= '9') {
            coef = (int)(c - '0');
        } else {
            sum += m[c] * coef;
            coef = 1;
        }
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int dec(const char *str, const int *m)
{
    int sum = 0;
    int coef = 1;

    size_t counts[10];
    for (int k = 0; k < 10; ++k) counts[k] = 0;

    for (int i = 0; str[i] != '\0'; ++i) {
        unsigned char c = (unsigned char)str[i];
        if (c >= (unsigned char)'2' && c <= (unsigned char)'9') {
            coef = (int)(c - (unsigned char)'0');
        } else {
            counts[coef]++;
            coef = 1;
        }
    }

    const int32_t *mt = (const int32_t *)m;
    int32_t *buf[10];
    size_t idx[10];
    for (int k = 0; k < 10; ++k) {
        buf[k] = (int32_t *)0;
        idx[k] = 0;
    }
    for (int k = 1; k <= 9; ++k) {
        if (counts[k] != 0) {
            buf[k] = (int32_t *)__builtin_alloca(counts[k] * sizeof(int32_t));
        }
    }

    coef = 1;
    for (int i = 0; str[i] != '\0'; ++i) {
        unsigned char c = (unsigned char)str[i];
        if (c >= (unsigned char)'2' && c <= (unsigned char)'9') {
            coef = (int)(c - (unsigned char)'0');
        } else {
            buf[coef][idx[coef]++] = mt[(uint32_t)c];
            coef = 1;
        }
    }

    size_t vl1 = __riscv_vsetvl_e32m1((size_t)1);

    for (int k = 1; k <= 9; ++k) {
        size_t n = counts[k];
        if (n == 0) continue;

        size_t vlmax = __riscv_vsetvl_e32m1(n);
        vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

        for (size_t j = 0; j < n; ) {
            size_t vl = __riscv_vsetvl_e32m1(n - j);
            vint32m1_t v = __riscv_vle32_v_i32m1(buf[k] + j, vl);
            vsum = __riscv_vadd_vv_i32m1_tu(vsum, vsum, v, vl);
            j += vl;
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
        int32_t bin_sum;
        __riscv_vse32_v_i32m1(&bin_sum, vred, vl1);

        sum += (int)(bin_sum * (int32_t)k);
    }

    return sum;
}

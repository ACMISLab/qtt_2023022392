/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3835
 * Dataset record id: teacher::codenet_930e2ded7d0aa68f_simple_seed::grounded_direct_v1
 * sample_id: codenet_930e2ded7d0aa68f_simple_seed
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
int strtoint(const char *restrict s, int len) {
    int n = 0;
    int digit = 1;
    for (int i = len - 1; i >= 0; --i, digit *= 10) {
        n += digit * (s[i] - '0');
    }
    return n;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int strtoint(const char *restrict s, int len)
{
    if (len <= 0) {
        return 0;
    }

    int32_t terms[len];
    int32_t digit = 1;
    int j = 0;
    for (int i = len - 1; i >= 0; --i) {
        terms[j++] = digit * (int32_t)((unsigned char)s[i] - (unsigned char)'0');
        digit *= 10;
    }

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < len;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(len - i));
        vint32m1_t v = __riscv_vle32_v_i32m1(terms + i, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
        i += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vres = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int32_t n = 0;
    __riscv_vse32_v_i32m1(&n, vres, 1);
    return (int)n;
}

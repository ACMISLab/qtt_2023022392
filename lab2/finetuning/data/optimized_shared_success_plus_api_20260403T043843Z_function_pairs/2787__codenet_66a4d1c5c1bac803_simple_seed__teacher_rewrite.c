/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2787
 * Dataset record id: teacher::codenet_66a4d1c5c1bac803_simple_seed::grounded_direct_v1
 * sample_id: codenet_66a4d1c5c1bac803_simple_seed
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
int parse_scaled_roman(const char *n) {
    int res = 0;
    int idx = 0;

    while (n[idx] != '\0') {
        int current = 1;
        if (n[idx] >= '2' && n[idx] <= '9') {
            current = n[idx] - '0';
            idx++;
        }
        if (n[idx] == '\0') {
            break;
        }

        switch (n[idx]) {
            case 'm': current *= 1000; break;
            case 'c': current *= 100; break;
            case 'x': current *= 10; break;
            default: break;
        }

        idx++;
        res += current;
    }

    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int parse_scaled_roman(const char *n)
{
    size_t len = 0;
    while (n[len] != '\0') {
        len++;
    }

    size_t cap = (len == 0) ? (size_t)1 : len;
    int32_t values[cap];

    size_t idx = 0;
    size_t count = 0;

    while (n[idx] != '\0') {
        int current = 1;

        unsigned char c = (unsigned char)n[idx];
        if (c >= (unsigned char)'2' && c <= (unsigned char)'9') {
            current = (int)(c - (unsigned char)'0');
            idx++;
        }
        if (n[idx] == '\0') {
            break;
        }

        char r = n[idx];
        if (r == 'm') {
            current *= 1000;
        } else if (r == 'c') {
            current *= 100;
        } else if (r == 'x') {
            current *= 10;
        }

        idx++;
        values[count++] = (int32_t)current;
    }

    if (count == 0) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvl_e32m1(count);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    size_t i = 0;
    while (i < count) {
        size_t vl = __riscv_vsetvl_e32m1(count - i);
        vint32m1_t v = __riscv_vle32_v_i32m1(values + i, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
        i += vl;
    }

    (void)__riscv_vsetvl_e32m1(vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    return (int)__riscv_vmv_x_s_i32m1_i32(red);
}

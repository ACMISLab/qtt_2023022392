/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2518
 * Dataset record id: teacher::codenet_5ae57880301e9117_simple_seed::grounded_direct_v1
 * sample_id: codenet_5ae57880301e9117_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int toInt(const char *s) {
    int res = 0;
    int i = 0;
    while (s[i] != '\0') {
        int is_digit = (s[i] >= '0' && s[i] <= '9');
        int k = is_digit ? (s[i] - '0') : 1;
        i += is_digit;
        char unit = s[i];
        int b = 1;
        switch (unit) {
            case 'm':
                b = 1000;
                break;
            case 'c':
                b = 100;
                break;
            case 'x':
                b = 10;
                break;
            default:
                b = 1;
                break;
        }
        res += k * b;
        i += (unit != '\0');
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int toInt(const char *s)
{
    int res = 0;
    int i = 0;
    const unsigned char *us = (const unsigned char *)s;

    while (us[i] != (unsigned char)0) {
        int32_t terms[256];
        int term_count = 0;

        while (us[i] != (unsigned char)0 && term_count < (int)(sizeof(terms) / sizeof(terms[0]))) {
            unsigned char c = us[i];
            int is_digit = (c >= (unsigned char)'0' && c <= (unsigned char)'9');
            int k = is_digit ? (int)(c - (unsigned char)'0') : 1;
            i += is_digit;

            unsigned char unit = us[i];
            int b;
            switch (unit) {
                case (unsigned char)'m':
                    b = 1000;
                    break;
                case (unsigned char)'c':
                    b = 100;
                    break;
                case (unsigned char)'x':
                    b = 10;
                    break;
                default:
                    b = 1;
                    break;
            }

            terms[term_count++] = (int32_t)(k * b);
            i += (unit != (unsigned char)0);
        }

        if (term_count > 0) {
            size_t vl_acc = __riscv_vsetvl_e32m1((size_t)term_count);
            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl_acc);

            int j = 0;
            while (j < term_count) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(term_count - j));
                vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(terms + j), vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
                j += (int)vl;
            }

            vint32m1_t acc0 = __riscv_vmv_v_x_i32m1(0, vl_acc);
            vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, acc0, vl_acc);
            res += (int)__riscv_vmv_x_s_i32m1_i32(vsum);
        }
    }

    return res;
}

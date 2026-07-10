/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3629
 * Dataset record id: teacher::codenet_8b5b3bd150cb3cad_simple_seed::grounded_direct_v1
 * sample_id: codenet_8b5b3bd150cb3cad_simple_seed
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
int parse_mcxi_value(const char *s) {
    int coe = 1, res = 0;
    for (int i = 0; s[i] != '\0'; ++i) {
        if ('0' <= s[i] && s[i] <= '9') {
            coe = s[i] - '0';
        } else {
            switch (s[i]) {
                case 'm': res += 1000 * coe; break;
                case 'c': res += 100 * coe; break;
                case 'x': res += 10 * coe; break;
                case 'i': res += coe; break;
                default: break;
            }
            coe = 1;
        }
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int parse_mcxi_value(const char *s)
{
    int32_t buf[256];
    size_t vl = __riscv_vsetvl_e32m1((size_t)(sizeof(buf) / sizeof(buf[0])));
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);
    int32_t tail_sum = 0;

    int pos = 0;
    unsigned char prev = 0;

    for (;;) {
        int k = 0;
        for (; k < (int)(sizeof(buf) / sizeof(buf[0])); ++k) {
            unsigned char c = (unsigned char)s[pos + k];
            if (c == 0)
                break;

            int coef = 1;
            unsigned char p = (k == 0) ? prev : (unsigned char)s[pos + k - 1];
            if (p >= (unsigned char)'0' && p <= (unsigned char)'9')
                coef = (int)(p - (unsigned char)'0');

            int mul = 0;
            if (c == (unsigned char)'m') mul = 1000;
            else if (c == (unsigned char)'c') mul = 100;
            else if (c == (unsigned char)'x') mul = 10;
            else if (c == (unsigned char)'i') mul = 1;

            buf[k] = (mul != 0) ? (int32_t)(mul * coef) : 0;
        }

        if (k == 0)
            break;

        int i = 0;
        for (; i + (int)vl <= k; i += (int)vl) {
            vint32m1_t v = __riscv_vle32_v_i32m1(buf + i, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
        }
        for (; i < k; ++i) {
            tail_sum += buf[i];
        }

        pos += k;
        prev = (unsigned char)s[pos - 1];
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);

    int32_t sum_vec = 0;
    size_t vl1 = __riscv_vsetvl_e32m1(1);
    __riscv_vse32_v_i32m1(&sum_vec, vred, vl1);

    return (int)(sum_vec + tail_sum);
}

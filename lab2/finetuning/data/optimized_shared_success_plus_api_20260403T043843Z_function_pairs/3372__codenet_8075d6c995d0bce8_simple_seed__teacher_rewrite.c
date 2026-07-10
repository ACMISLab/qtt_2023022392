/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3372
 * Dataset record id: teacher::codenet_8075d6c995d0bce8_simple_seed::grounded_direct_v1
 * sample_id: codenet_8075d6c995d0bce8_simple_seed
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
int mtoi(const char *s){
    int sum = 0;
    int co = 1;
    for (int i = 0; s[i] != '\0'; ++i) {
        if (s[i] >= '1' && s[i] <= '9') {
            co = s[i] - '0';
        } else {
            int base = 0;
            switch (s[i]) {
                case 'm': base = 1000; break;
                case 'c': base = 100; break;
                case 'x': base = 10; break;
                case 'i': base = 1; break;
                default: break;
            }
            sum += base * co;
            co = 1;
        }
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int mtoi(const char *s)
{
    int sum = 0;
    int co = 1;

    int32_t buf[64];
    int buf_n = 0;

    for (int i = 0; s[i] != '\0'; ++i) {
        unsigned char c = (unsigned char)s[i];
        if (c >= (unsigned char)'1' && c <= (unsigned char)'9') {
            co = (int)(c - (unsigned char)'0');
        } else {
            int base = 0;
            switch (c) {
                case (unsigned char)'m': base = 1000; break;
                case (unsigned char)'c': base = 100; break;
                case (unsigned char)'x': base = 10; break;
                case (unsigned char)'i': base = 1; break;
                default: break;
            }

            buf[buf_n++] = (int32_t)(base * co);
            co = 1;

            if (buf_n == (int)(sizeof(buf) / sizeof(buf[0]))) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)buf_n);
                int vstep = (int)vl;
                vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);

                int idx = 0;
                for (; idx + vstep <= buf_n; idx += vstep) {
                    vint32m1_t v = __riscv_vle32_v_i32m1(buf + idx, vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
                }

                int tail = 0;
                for (; idx < buf_n; ++idx) {
                    tail += (int)buf[idx];
                }

                vint32m1_t acc0 = __riscv_vmv_v_x_i32m1(0, vl);
                vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, acc0, vl);
                size_t vl1 = __riscv_vsetvl_e32m1(1);
                int32_t tmp = 0;
                __riscv_vse32_v_i32m1(&tmp, red, vl1);
                sum += (int)tmp + tail;

                buf_n = 0;
            }
        }
    }

    if (buf_n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)buf_n);
        int vstep = (int)vl;
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);

        int idx = 0;
        for (; idx + vstep <= buf_n; idx += vstep) {
            vint32m1_t v = __riscv_vle32_v_i32m1(buf + idx, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
        }

        int tail = 0;
        for (; idx < buf_n; ++idx) {
            tail += (int)buf[idx];
        }

        vint32m1_t acc0 = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, acc0, vl);
        size_t vl1 = __riscv_vsetvl_e32m1(1);
        int32_t tmp = 0;
        __riscv_vse32_v_i32m1(&tmp, red, vl1);
        sum += (int)tmp + tail;
    }

    return sum;
}

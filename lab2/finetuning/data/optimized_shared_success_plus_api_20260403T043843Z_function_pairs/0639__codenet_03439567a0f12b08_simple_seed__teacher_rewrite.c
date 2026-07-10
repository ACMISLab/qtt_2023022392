/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0639
 * Dataset record id: teacher::codenet_03439567a0f12b08_simple_seed::grounded_direct_v1
 * sample_id: codenet_03439567a0f12b08_simple_seed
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
int to_val(const char *s, const char ch[4], const int value[4]) {
    int ret = 0;
    for (int i = 0; s[i] != '\0'; ++i) {
        int v = 1;
        if (s[i] >= '2' && s[i] <= '9') {
            v = s[i] - '0';
            ++i;
            if (s[i] == '\0') {
                break;
            }
        }
        for (int j = 0; j < 4; ++j) {
            if (s[i] == ch[j]) {
                ret += value[j] * v;
            }
        }
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int to_val(const char *s, const char ch[4], const int value[4])
{
    int32_t table[256];
    for (int i = 0; i < 256; ++i) {
        table[i] = 0;
    }
    for (int j = 0; j < 4; ++j) {
        table[(unsigned char)ch[j]] += (int32_t)value[j];
    }

    int ret = 0;
    int32_t buf[256];
    int buf_n = 0;

    for (int i = 0; s[i] != '\0'; ++i) {
        int v = 1;
        unsigned char c = (unsigned char)s[i];
        if (c >= (unsigned char)'2' && c <= (unsigned char)'9') {
            v = (int)(c - (unsigned char)'0');
            ++i;
            if (s[i] == '\0') {
                break;
            }
            c = (unsigned char)s[i];
        }

        buf[buf_n++] = (int32_t)(table[c] * (int32_t)v);

        if (buf_n == 256) {
            unsigned long k = 0;
            unsigned long n = (unsigned long)buf_n;

            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, 1);

            while (k < n) {
                unsigned long vl = __riscv_vsetvl_e32m1(n - k);
                vint32m1_t vchunk = __riscv_vle32_v_i32m1(buf + k, vl);
                vacc = __riscv_vredsum_vs_i32m1_i32m1(vchunk, vacc, vl);
                k += vl;
            }

            ret += __riscv_vmv_x_s_i32m1_i32(vacc);

            buf_n = 0;
        }
    }

    if (buf_n > 0) {
        unsigned long k = 0;
        unsigned long n = (unsigned long)buf_n;

        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, 1);

        while (k < n) {
            unsigned long vl = __riscv_vsetvl_e32m1(n - k);
            vint32m1_t vchunk = __riscv_vle32_v_i32m1(buf + k, vl);
            vacc = __riscv_vredsum_vs_i32m1_i32m1(vchunk, vacc, vl);
            k += vl;
        }

        ret += __riscv_vmv_x_s_i32m1_i32(vacc);
    }

    return ret;
}

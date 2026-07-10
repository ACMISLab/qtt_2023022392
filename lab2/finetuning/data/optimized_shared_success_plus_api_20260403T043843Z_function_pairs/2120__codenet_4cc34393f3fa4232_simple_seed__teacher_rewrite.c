/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2120
 * Dataset record id: teacher::codenet_4cc34393f3fa4232_simple_seed::grounded_direct_v1
 * sample_id: codenet_4cc34393f3fa4232_simple_seed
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
int simple_seed(char *restrict c, int L) {
    extern int atoi(const char *);
    for (int i = 0; i < L - 1; ++i) {
        for (int j = i + 1; j < L; ++j) {
            char ci = c[i];
            char cj = c[j];
            int swap = ci < cj;
            c[i] = swap ? cj : ci;
            c[j] = swap ? ci : cj;
        }
    }
    return atoi(c);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(char *restrict c, int L)
{
    int atoi(const char *);
    if (L > 1) {
        int counts[256];
        for (int k = 0; k < 256; ++k) {
            counts[k] = 0;
        }

        const unsigned char *ubase = (const unsigned char *)c;
        for (int i = 0; i < L; ++i) {
            counts[ubase[i]]++;
        }

        int out = 0;

        if (((char)-1) < 0) {
            int8_t *base = (int8_t *)c;
            for (int sval = 127; sval >= -128; --sval) {
                unsigned char idx = (unsigned char)(signed char)sval;
                int cnt = counts[idx];
                while (cnt > 0) {
                    size_t vl = __riscv_vsetvl_e8m1((size_t)cnt);
                    vint8m1_t v = __riscv_vmv_v_x_i8m1((int8_t)sval, vl);
                    __riscv_vse8_v_i8m1(base + out, v, vl);
                    out += (int)vl;
                    cnt -= (int)vl;
                }
            }
        } else {
            int8_t *base = (int8_t *)c;
            for (int val = 255; val >= 0; --val) {
                int cnt = counts[val];
                while (cnt > 0) {
                    size_t vl = __riscv_vsetvl_e8m1((size_t)cnt);
                    vint8m1_t v = __riscv_vmv_v_x_i8m1((int8_t)val, vl);
                    __riscv_vse8_v_i8m1(base + out, v, vl);
                    out += (int)vl;
                    cnt -= (int)vl;
                }
            }
        }
    }
    return atoi(c);
}

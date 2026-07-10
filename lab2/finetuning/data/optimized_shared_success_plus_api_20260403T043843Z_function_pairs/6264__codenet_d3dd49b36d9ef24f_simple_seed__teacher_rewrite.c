/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6264
 * Dataset record id: teacher::codenet_d3dd49b36d9ef24f_simple_seed::whitelist_strict_v1
 * sample_id: codenet_d3dd49b36d9ef24f_simple_seed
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
int change(const char *s, const int *t) {
    int res = 0;
    int num = 0;
    for (int i = 0; s[i] != '\0'; ++i) {
        unsigned char c = (unsigned char)s[i];
        if (c >= '0' && c <= '9') {
            num = num * 10 + (int)(c - '0');
        } else {
            if (num == 0) {
                num = 1;
            }
            res += num * t[c];
            num = 0;
        }
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int change(const char *s, const int *t)
{
    int res = 0;
    int num = 0;
    int i = 0;
    int done = 0;

    while (!done) {
        int32_t contrib[256];
        int count = 0;

        for (; count < 256; ++count, ++i) {
            unsigned char c = (unsigned char)s[i];
            if (c == (unsigned char)'\0') {
                done = 1;
                break;
            }
            if (c >= (unsigned char)'0' && c <= (unsigned char)'9') {
                num = num * 10 + (int)(c - (unsigned char)'0');
                contrib[count] = 0;
            } else {
                int n = num;
                if (n == 0) n = 1;
                contrib[count] = (int32_t)(n * t[c]);
                num = 0;
            }
        }

        size_t vlmax = __riscv_vsetvl_e32m1(256u);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        int j = 0;
        while (j < count) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - j));
            vint32m1_t v = __riscv_vle32_v_i32m1(contrib + j, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
            j += (int)vl;
        }

        __riscv_vsetvl_e32m1(vlmax);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        res += __riscv_vmv_x_s_i32m1_i32(red);
    }

    return res;
}

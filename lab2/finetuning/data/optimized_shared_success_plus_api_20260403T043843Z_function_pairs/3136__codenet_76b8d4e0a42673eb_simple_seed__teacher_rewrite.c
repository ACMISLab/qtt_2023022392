/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3136
 * Dataset record id: teacher::codenet_76b8d4e0a42673eb_simple_seed::grounded_direct_v1
 * sample_id: codenet_76b8d4e0a42673eb_simple_seed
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
int to_number1(const char *s, const int mp[256], const unsigned char vec[256]) {
    int num = 0;
    for (int i = 0; s[i] != '\0';) {
        unsigned char c = (unsigned char)s[i];
        if (vec[c] && s[i + 1] != '\0') {
            unsigned char c2 = (unsigned char)s[i + 1];
            num += mp[c] * mp[c2];
            i += 2;
        } else {
            num += mp[c];
            i += 1;
        }
    }
    return num;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int to_number1(const char *s, const int mp[256], const unsigned char vec[256])
{
    int num = 0;

    int len = 0;
    while (s[len] != '\0') {
        len++;
    }

    enum { BUF_CAP = 256 };
    int32_t contrib_buf[BUF_CAP];
    int buf_n = 0;

    int i = 0;
    while (i < len) {
        unsigned char c = (unsigned char)s[i];
        int contrib;
        if (vec[c] && (i + 1) < len) {
            unsigned char c2 = (unsigned char)s[i + 1];
            contrib = mp[c] * mp[c2];
            i += 2;
        } else {
            contrib = mp[c];
            i += 1;
        }

        contrib_buf[buf_n++] = (int32_t)contrib;

        if (buf_n == BUF_CAP) {
            size_t vlmax = __riscv_vsetvl_e32m1((size_t)buf_n);
            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
            vint32m1_t vzero = vacc;
            int j = 0;
            while (j < buf_n) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(buf_n - j));
                vint32m1_t v = __riscv_vle32_v_i32m1(contrib_buf + j, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
                j += (int)vl;
            }
            vint32m1_t sumv = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
            int32_t tmp = 0;
            __riscv_vse32_v_i32m1(&tmp, sumv, 1);
            num += (int)tmp;
            buf_n = 0;
        }
    }

    if (buf_n != 0) {
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)buf_n);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vzero = vacc;
        int j = 0;
        while (j < buf_n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(buf_n - j));
            vint32m1_t v = __riscv_vle32_v_i32m1(contrib_buf + j, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
            j += (int)vl;
        }
        vint32m1_t sumv = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        int32_t tmp = 0;
        __riscv_vse32_v_i32m1(&tmp, sumv, 1);
        num += (int)tmp;
    }

    return num;
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2257
 * Dataset record id: teacher::codenet_51aff08e2151c7bf_simple_seed::grounded_direct_v1
 * sample_id: codenet_51aff08e2151c7bf_simple_seed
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
int decode(const char *s, const int *tbl) {
    int ret = 0;
    for (int i = 0; s[i] != '\0'; ++i) {
        unsigned char c = (unsigned char)s[i];
        if (!(c >= '0' && c <= '9')) {
            int t = 1;
            if (i > 0) {
                unsigned char p = (unsigned char)s[i - 1];
                if (p >= '0' && p <= '9') {
                    t = (int)(p - '0');
                }
            }
            ret += t * tbl[c];
        }
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int decode(const char *s, const int *tbl)
{
    int ret = 0;

    enum { BUF = 256 };
    int32_t buf[10][BUF];
    int n[10] = {0};

    int prev_is_digit = 0;
    int prev_digit = 0;

    const unsigned char *p = (const unsigned char *)s;

    for (int i = 0;; ++i) {
        unsigned char c = p[i];
        if (c == (unsigned char)'\0') {
            break;
        }

        int is_digit = (c >= (unsigned char)'0' && c <= (unsigned char)'9');
        if (!is_digit) {
            int t = prev_is_digit ? prev_digit : 1;
            if (t > 0) {
                int k = n[t]++;
                buf[t][k] = (int32_t)tbl[c];
                if (n[t] == BUF) {
                    size_t cnt = (size_t)BUF;
                    size_t vlmax = __riscv_vsetvl_e32m1(cnt);
                    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

                    size_t idx = 0;
                    while (idx < cnt) {
                        size_t vl = __riscv_vsetvl_e32m1(cnt - idx);
                        vint32m1_t x = __riscv_vle32_v_i32m1(&buf[t][idx], vl);
                        if (t != 1) {
                            x = __riscv_vmul_vx_i32m1(x, t, vl);
                        }
                        vacc = __riscv_vadd_vv_i32m1_tu(vacc, vacc, x, vl);
                        idx += vl;
                    }

                    vint32m1_t red =
                        __riscv_vredsum_vs_i32m1_i32m1(vacc, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
                    ret += __riscv_vmv_x_s_i32m1_i32(red);
                    n[t] = 0;
                }
            }
        }

        prev_is_digit = is_digit;
        prev_digit = is_digit ? (int)(c - (unsigned char)'0') : 0;
    }

    for (int t = 1; t <= 9; ++t) {
        size_t cnt = (size_t)n[t];
        if (!cnt) {
            continue;
        }

        size_t vlmax = __riscv_vsetvl_e32m1(cnt);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        size_t idx = 0;
        while (idx < cnt) {
            size_t vl = __riscv_vsetvl_e32m1(cnt - idx);
            vint32m1_t x = __riscv_vle32_v_i32m1(&buf[t][idx], vl);
            if (t != 1) {
                x = __riscv_vmul_vx_i32m1(x, t, vl);
            }
            vacc = __riscv_vadd_vv_i32m1_tu(vacc, vacc, x, vl);
            idx += vl;
        }

        vint32m1_t red =
            __riscv_vredsum_vs_i32m1_i32m1(vacc, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
        ret += __riscv_vmv_x_s_i32m1_i32(red);
    }

    return ret;
}

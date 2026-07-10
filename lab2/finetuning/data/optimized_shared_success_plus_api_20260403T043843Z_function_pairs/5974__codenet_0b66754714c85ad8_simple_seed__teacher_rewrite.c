/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5974
 * Dataset record id: teacher::codenet_0b66754714c85ad8_simple_seed::whitelist_strict_v1
 * sample_id: codenet_0b66754714c85ad8_simple_seed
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
int compute_weighted_sum(const char *s, int (*hoge)(char)) {
    int ret = 0;
    int num = 1;
    for (int i = 0; s[i] != '\0'; ++i) {
        if ('a' <= s[i] && s[i] <= 'z') {
            ret += num * hoge(s[i]);
            num = 1;
        } else {
            num = s[i] - '0';
        }
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_weighted_sum(const char *s, int (*hoge)(char))
{
    int num = 1;

    int32_t contrib_buf[256];
    size_t contrib_len = 0;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0;; ++i) {
        char c = s[i];
        if (c == '\0')
            break;

        if ('a' <= c && c <= 'z') {
            contrib_buf[contrib_len++] = (int32_t)(num * hoge(c));
            num = 1;

            if (contrib_len == (sizeof(contrib_buf) / sizeof(contrib_buf[0]))) {
                size_t j = 0;

                while (j < contrib_len) {
                    size_t vl = __riscv_vsetvl_e32m1(contrib_len - j);
                    vint32m1_t v = __riscv_vle32_v_i32m1(contrib_buf + j, vl);
                    vacc = __riscv_vadd_vv_i32m1_tu(vacc, vacc, v, vl);
                    j += vl;
                }

                contrib_len = 0;
            }
        } else {
            num = (int)c - (int)'0';
        }
    }

    if (contrib_len) {
        size_t j = 0;

        while (j < contrib_len) {
            size_t vl = __riscv_vsetvl_e32m1(contrib_len - j);
            vint32m1_t v = __riscv_vle32_v_i32m1(contrib_buf + j, vl);
            vacc = __riscv_vadd_vv_i32m1_tu(vacc, vacc, v, vl);
            j += vl;
        }
    }

    vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(red);
}

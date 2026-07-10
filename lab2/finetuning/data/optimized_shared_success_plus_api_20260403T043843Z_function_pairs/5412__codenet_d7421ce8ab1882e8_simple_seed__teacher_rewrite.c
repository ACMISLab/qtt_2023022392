/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5412
 * Dataset record id: teacher::codenet_d7421ce8ab1882e8_simple_seed::grounded_direct_v1
 * sample_id: codenet_d7421ce8ab1882e8_simple_seed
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
int decode_simple(const char *num, int n, const char *dig) {
    int ans = 0;
    int coef = 1;
    for (int i = 0; i < n; ++i) {
        if (num[i] >= '2' && num[i] <= '9') {
            coef = num[i] - '0';
        } else {
            int place = 1;
            for (int j = 0; j < 4; ++j) {
                if (dig[j] == num[i]) {
                    ans += coef * place;
                }
                place *= 10;
            }
            coef = 1;
        }
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int decode_simple(const char *num, int n, const char *dig)
{
    if (n <= 0) {
        return 0;
    }

    int32_t map[256];
    for (int i = 0; i < 256; ++i) {
        map[i] = 0;
    }
    map[(unsigned char)dig[0]] += 1;
    map[(unsigned char)dig[1]] += 10;
    map[(unsigned char)dig[2]] += 100;
    map[(unsigned char)dig[3]] += 1000;

    enum { BUF_CAP = 256 };
    int32_t buf[BUF_CAP];
    int buf_len = 0;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)BUF_CAP);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    int coef = 1;
    for (int i = 0; i < n; ++i) {
        unsigned char c = (unsigned char)num[i];
        if (c >= (unsigned char)'2' && c <= (unsigned char)'9') {
            coef = (int)(c - (unsigned char)'0');
            continue;
        }

        buf[buf_len++] = (int32_t)(coef * map[c]);
        coef = 1;

        if (buf_len == BUF_CAP) {
            for (size_t k = 0; k < (size_t)BUF_CAP;) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)BUF_CAP - k);
                vint32m1_t v = __riscv_vle32_v_i32m1(buf + k, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
                k += vl;
            }
            buf_len = 0;
        }
    }

    for (size_t k = 0; k < (size_t)buf_len;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)buf_len - k);
        vint32m1_t v = __riscv_vle32_v_i32m1(buf + k, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
        k += vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vsum);
}

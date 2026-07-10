/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5208
 * Dataset record id: teacher::codenet_ce5605d76be1d2e3_simple_seed::grounded_direct_v1
 * sample_id: codenet_ce5605d76be1d2e3_simple_seed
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
int toint(const char *s, int n, const int *M) {
    int res = 0;
    for (int i = 0; i < n; ++i) {
        unsigned char c = (unsigned char)s[i];
        if (c >= '2' && c <= '9' && i + 1 < n) {
            res += M[(unsigned char)s[i + 1]] * (c - '0');
            ++i;
        } else {
            res += M[c];
        }
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int toint(const char *s, int n, const int *M)
{
    int i = 0;

    int32_t buf[256];
    int buf_len = 0;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)(sizeof(buf) / sizeof(buf[0])));
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    while (i < n) {
        unsigned char c = (unsigned char)s[i];
        int32_t contrib;

        if (c >= (unsigned char)'2' && c <= (unsigned char)'9' && (i + 1) < n) {
            unsigned char nxt = (unsigned char)s[i + 1];
            contrib = (int32_t)M[nxt] * (int32_t)(c - (unsigned char)'0');
            i += 2;
        } else {
            contrib = (int32_t)M[c];
            i += 1;
        }

        buf[buf_len++] = contrib;

        if (buf_len == (int)vlmax) {
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)buf, vlmax);
            vacc = __riscv_vadd_vv_i32m1(vacc, v, vlmax);
            buf_len = 0;
        }
    }

    if (buf_len > 0) {
        size_t pad = vlmax - (size_t)buf_len;
        if (pad != 0) {
            size_t vl = __riscv_vsetvl_e32m1(pad);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(buf + buf_len, vzero, vl);
        }
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)buf, vlmax);
        vacc = __riscv_vadd_vv_i32m1(vacc, v, vlmax);
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int32_t sum = 0;
    __riscv_vse32_v_i32m1(&sum, red, 1);
    return (int)sum;
}

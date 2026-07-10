/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1973
 * Dataset record id: teacher::codenet_474c677c317c884a_simple_seed::grounded_direct_v1
 * sample_id: codenet_474c677c317c884a_simple_seed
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
int toInt(const char *s) {
    int ans = 0;
    int tmp = 1;
    for (int i = 0; s[i] != '\0'; ++i) {
        char ch = s[i];
        if (ch >= '0' && ch <= '9') {
            tmp = ch - '0';
        } else {
            int unit = (ch == 'm') * 1000 + (ch == 'c') * 100 + (ch == 'x') * 10 + (ch == 'i');
            ans += tmp * unit;
            tmp = 1;
        }
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int toInt(const char *s)
{
    int ans = 0;
    int tmp = 1;

    int32_t contrib_buf[256];
    size_t contrib_count = 0;

    for (const unsigned char *p = (const unsigned char *)s; *p != (unsigned char)0; ++p) {
        unsigned char ch = *p;
        if (ch >= (unsigned char)'0' && ch <= (unsigned char)'9') {
            tmp = (int)(ch - (unsigned char)'0');
        } else {
            int unit = (ch == (unsigned char)'m') * 1000 +
                       (ch == (unsigned char)'c') * 100 +
                       (ch == (unsigned char)'x') * 10 +
                       (ch == (unsigned char)'i');
            contrib_buf[contrib_count++] = (int32_t)(tmp * unit);
            tmp = 1;

            if (contrib_count == 256) {
                size_t n = contrib_count;
                size_t vl = __riscv_vsetvl_e32m1(n);
                vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);

                size_t i = 0;
                size_t vec_n = (vl != 0) ? (n / vl) * vl : 0;
                for (; i < vec_n; i += vl) {
                    vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(contrib_buf + i), vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
                }

                int32_t tail = 0;
                for (; i < n; ++i) {
                    tail += contrib_buf[i];
                }

                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
                int32_t partial = 0;
                __riscv_vse32_v_i32m1(&partial, vsum, 1);
                ans += (int)(partial + tail);
                contrib_count = 0;
            }
        }
    }

    if (contrib_count != 0) {
        size_t n = contrib_count;
        size_t vl = __riscv_vsetvl_e32m1(n);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);

        size_t i = 0;
        size_t vec_n = (vl != 0) ? (n / vl) * vl : 0;
        for (; i < vec_n; i += vl) {
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(contrib_buf + i), vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
        }

        int32_t tail = 0;
        for (; i < n; ++i) {
            tail += contrib_buf[i];
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
        int32_t partial = 0;
        __riscv_vse32_v_i32m1(&partial, vsum, 1);
        ans += (int)(partial + tail);
    }

    return ans;
}

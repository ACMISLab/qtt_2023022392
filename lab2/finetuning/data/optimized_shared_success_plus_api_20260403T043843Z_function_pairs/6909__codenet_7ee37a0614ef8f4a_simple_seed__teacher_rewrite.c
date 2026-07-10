/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6909
 * Dataset record id: teacher::codenet_7ee37a0614ef8f4a_simple_seed::grounded_direct_v1
 * sample_id: codenet_7ee37a0614ef8f4a_simple_seed
 * split: val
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
int parse_mcx_value(const char *s) {
    int n = 0;
    for (int i = 0; s[i] != '\0'; ++i) {
        int d = 1;
        if (s[i] >= '0' && s[i] <= '9') {
            d = s[i] - '0';
            ++i;
            if (s[i] == '\0') {
                n += d;
                break;
            }
        }
        switch (s[i]) {
            case 'm': d *= 1000; break;
            case 'c': d *= 100; break;
            case 'x': d *= 10; break;
            default: break;
        }
        n += d;
    }
    return n;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int parse_mcx_value(const char *s)
{
    int n = 0;

    int32_t contrib_buf[256];
    int buf_len = 0;

    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    const vint32m1_t vzero_max = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; s[i] != '\0'; ++i) {
        int d = 1;
        char ch = s[i];

        if (ch >= '0' && ch <= '9') {
            d = (int)(ch - '0');
            ++i;
            if (s[i] == '\0') {
                contrib_buf[buf_len++] = (int32_t)d;
                break;
            }
            ch = s[i];
        }

        switch (ch) {
            case 'm': d *= 1000; break;
            case 'c': d *= 100; break;
            case 'x': d *= 10; break;
            default: break;
        }

        contrib_buf[buf_len++] = (int32_t)d;

        if (buf_len == 256) {
            vint32m1_t vacc = vzero_max;
            int idx = 0;
            while (idx < buf_len) {
                const size_t vl = __riscv_vsetvl_e32m1((size_t)(buf_len - idx));
                const vint32m1_t v = __riscv_vle32_v_i32m1(contrib_buf + idx, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
                idx += (int)vl;
            }
            const vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero_max, vlmax);
            n += __riscv_vmv_x_s_i32m1_i32(vsum);
            buf_len = 0;
        }
    }

    if (buf_len != 0) {
        vint32m1_t vacc = vzero_max;
        int idx = 0;
        while (idx < buf_len) {
            const size_t vl = __riscv_vsetvl_e32m1((size_t)(buf_len - idx));
            const vint32m1_t v = __riscv_vle32_v_i32m1(contrib_buf + idx, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
            idx += (int)vl;
        }
        const vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero_max, vlmax);
        n += __riscv_vmv_x_s_i32m1_i32(vsum);
    }

    return n;
}

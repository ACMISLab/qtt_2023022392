/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5991
 * Dataset record id: teacher::codenet_1e8d2fff74d85ef1_simple_seed::whitelist_strict_v1
 * sample_id: codenet_1e8d2fff74d85ef1_simple_seed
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
int decode(const char *s) {
    int res = 0;
    for (int i = 0; s[i] != '\0'; ++i) {
        char c = s[i];
        if (c >= '0' && c <= '9' && s[i + 1] != '\0') {
            char n = s[i + 1];
            int base = (n == 'm') ? 1000 : (n == 'c') ? 100 : (n == 'x') ? 10 : (n == 'i') ? 1 : 0;
            res += (c - '0') * base;
            ++i;
        } else {
            int base = (c == 'm') ? 1000 : (c == 'c') ? 100 : (c == 'x') ? 10 : (c == 'i') ? 1 : 0;
            res += base;
        }
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int decode(const char *s)
{
    enum { BUF_SZ = 256 };

    int32_t buf[BUF_SZ];
    int buf_count = 0;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)BUF_SZ);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; s[i] != '\0';) {
        char c = s[i];
        int contrib;

        if (c >= '0' && c <= '9' && s[i + 1] != '\0') {
            char n = s[i + 1];
            int base = (n == 'm') ? 1000 : (n == 'c') ? 100 : (n == 'x') ? 10 : (n == 'i') ? 1 : 0;
            contrib = (int)(c - '0') * base;
            i += 2;
        } else {
            int base = (c == 'm') ? 1000 : (c == 'c') ? 100 : (c == 'x') ? 10 : (c == 'i') ? 1 : 0;
            contrib = base;
            i += 1;
        }

        buf[buf_count++] = (int32_t)contrib;

        if (buf_count == BUF_SZ) {
            for (int j = 0; j < BUF_SZ; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(BUF_SZ - j));
                vint32m1_t v = __riscv_vle32_v_i32m1(buf + j, vl);
                vacc = __riscv_vadd_vv_i32m1_tu(vacc, vacc, v, vl);
                j += (int)vl;
            }
            buf_count = 0;
        }
    }

    for (int j = 0; j < buf_count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(buf_count - j));
        vint32m1_t v = __riscv_vle32_v_i32m1(buf + j, vl);
        vacc = __riscv_vadd_vv_i32m1_tu(vacc, vacc, v, vl);
        j += (int)vl;
    }

    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, __riscv_vmv_v_x_i32m1(0, 1), vlmax);
    return __riscv_vmv_x_s_i32m1_i32(red);
}

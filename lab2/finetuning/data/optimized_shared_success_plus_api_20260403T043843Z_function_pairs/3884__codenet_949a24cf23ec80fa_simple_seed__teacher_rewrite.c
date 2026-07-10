/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3884
 * Dataset record id: teacher::codenet_949a24cf23ec80fa_simple_seed::grounded_direct_v1
 * sample_id: codenet_949a24cf23ec80fa_simple_seed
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
int getInt(const char *s) {
    int ret = 0, c, i = 0;
    c = s[i];
    while (c != '\0' && (c < '0' || c > '9')) {
        i++;
        c = s[i];
    }
    while (c >= '0' && c <= '9') {
        ret *= 10;
        ret += c - '0';
        i++;
        c = s[i];
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int getInt(const char *s)
{
    static const int32_t pow10[10] = {
        1, 10, 100, 1000, 10000, 100000, 1000000, 10000000, 100000000, 1000000000};

    int ret = 0;
    const unsigned char *p = (const unsigned char *)s;
    unsigned char c = *p;

    while (c != '\0' && (c < (unsigned char)'0' || c > (unsigned char)'9')) {
        ++p;
        c = *p;
    }

    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    while (c >= (unsigned char)'0' && c <= (unsigned char)'9') {
        int32_t digits[9];
        int32_t weights[9];
        size_t m = 0;

        while (m < 9 && c >= (unsigned char)'0' && c <= (unsigned char)'9') {
            digits[m++] = (int32_t)(c - (unsigned char)'0');
            ++p;
            c = *p;
        }

        for (size_t i = 0; i < m; ++i) {
            weights[i] = pow10[m - 1 - i];
        }

        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
        size_t idx = 0;
        while (idx < m) {
            size_t vl = __riscv_vsetvl_e32m1(m - idx);
            vint32m1_t vdig = __riscv_vle32_v_i32m1((const int32_t *)(digits + idx), vl);
            vint32m1_t vwei = __riscv_vle32_v_i32m1((const int32_t *)(weights + idx), vl);
            vint32m1_t vprod = __riscv_vmul_vv_i32m1(vdig, vwei, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, vprod, vl);
            idx += vl;
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        int32_t block = __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax));

        ret = ret * (int)pow10[m] + (int)block;
    }

    return ret;
}

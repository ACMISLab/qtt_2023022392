/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0726
 * Dataset record id: teacher::codenet_0c2d693146f30e8e_simple_seed::grounded_direct_v1
 * sample_id: codenet_0c2d693146f30e8e_simple_seed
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
int add_weighted_symbol_strings(const char *s1, const char *s2, const int mp[256]) {
    int n1 = 0;
    int n2 = 0;
    int tmp = 1;

    for (int i = 0; s1[i] != '\0'; ++i) {
        char c = s1[i];
        if (c >= '0' && c <= '9') {
            tmp = c - '0';
            continue;
        }
        n1 += mp[(unsigned char)c] * tmp;
        tmp = 1;
    }

    tmp = 1;
    for (int i = 0; s2[i] != '\0'; ++i) {
        char c = s2[i];
        if (c >= '0' && c <= '9') {
            tmp = c - '0';
            continue;
        }
        n2 += mp[(unsigned char)c] * tmp;
        tmp = 1;
    }

    return n1 + n2;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int add_weighted_symbol_strings(const char *s1, const char *s2, const int mp[256])
{
    const size_t vl = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);
    int32_t buf[vl];
    size_t buf_count = 0;
    int tail_sum = 0;

#define FLUSH_BUF()                                                     \
    do {                                                                \
        const vint32m1_t v = __riscv_vle32_v_i32m1(buf, vl);            \
        vsum = __riscv_vadd_vv_i32m1(vsum, v, vl);                      \
        buf_count = 0;                                                  \
    } while (0)

    const char *s = s1;
    for (int pass = 0; pass < 2; ++pass, s = s2) {
        int tmp = 1;
        for (int i = 0; s[i] != '\0'; ++i) {
            const unsigned char c = (unsigned char)s[i];
            if (c >= (unsigned char)'0' && c <= (unsigned char)'9') {
                tmp = (int)(c - (unsigned char)'0');
                continue;
            }

            buf[buf_count++] = (int32_t)(mp[c] * tmp);
            tmp = 1;
            if (buf_count == vl) {
                FLUSH_BUF();
            }
        }
    }

    for (size_t i = 0; i < buf_count; ++i) {
        tail_sum += (int)buf[i];
    }

    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    const vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vl);
    const size_t vl1 = __riscv_vsetvl_e32m1(1);
    int32_t partial = 0;
    __riscv_vse32_v_i32m1(&partial, vred, vl1);

    return (int)partial + tail_sum;

#undef FLUSH_BUF
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0869
 * Dataset record id: teacher::codenet_15eb3a435f191a6e_simple_seed::grounded_direct_v1
 * sample_id: codenet_15eb3a435f191a6e_simple_seed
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
char *to_decimal_string(unsigned int n, char *restrict s) {
    int len = 0;
    do {
        s[len++] = (char)('0' + (n % 10u));
        n /= 10u;
    } while (n);

    int i = 0;
    int j = len - 1;
    while (i < j) {
        char t = s[i];
        s[i] = s[j];
        s[j] = t;
        ++i;
        --j;
    }

    s[len] = '\0';
    return s;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
char * to_decimal_string(unsigned int n, char *restrict s)
{
#include <stddef.h>
#include <stdint.h>
#include <riscv_vector.h>

    int32_t n_vals[10];
    int32_t q_vals[10];
    int count = 0;

    unsigned int cur = n;
    do {
        n_vals[count] = (int32_t)cur;
        unsigned int q = cur / 10u;
        q_vals[count] = (int32_t)q;
        cur = q;
        ++count;
    } while (cur != 0u && count < 10);

    int32_t digit_chars[10];
    size_t vl32 = __riscv_vsetvl_e32m1((size_t)count);
    vint32m1_t vn = __riscv_vle32_v_i32m1(n_vals, vl32);
    vint32m1_t vq = __riscv_vle32_v_i32m1(q_vals, vl32);
    vint32m1_t vqneg10 = __riscv_vmul_vx_i32m1(vq, -10, vl32);
    vint32m1_t vdigit = __riscv_vadd_vv_i32m1(vn, vqneg10, vl32);
    vint32m1_t vch32 = __riscv_vadd_vx_i32m1(vdigit, (int32_t)'0', vl32);
    __riscv_vse32_v_i32m1(digit_chars, vch32, vl32);

    size_t vl8 = __riscv_vsetvl_e8m1((size_t)count);
    vuint8m1_t vdigits = __riscv_vlse8_v_u8m1((const uint8_t *)digit_chars,
                                              (ptrdiff_t)sizeof(int32_t), vl8);
    vuint8m1_t vid = __riscv_vid_v_u8m1(vl8);
    vuint8m1_t vlast = __riscv_vmv_v_x_u8m1((uint8_t)(count - 1), vl8);
    vuint8m1_t ridx = __riscv_vsub_vv_u8m1(vlast, vid, vl8);
    vuint8m1_t vrev = __riscv_vrgather_vv_u8m1(vdigits, ridx, vl8);
    __riscv_vse8_v_u8m1((uint8_t *)s, vrev, vl8);

    s[count] = '\0';
    return s;
}

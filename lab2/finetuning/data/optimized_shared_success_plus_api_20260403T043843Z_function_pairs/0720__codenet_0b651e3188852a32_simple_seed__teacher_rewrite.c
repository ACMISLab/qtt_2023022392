/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0720
 * Dataset record id: teacher::codenet_0b651e3188852a32_simple_seed::grounded_direct_v1
 * sample_id: codenet_0b651e3188852a32_simple_seed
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
int transform(const char *str){
    int num = 0;
    for (int j = 0; str[j] != '\0'; ++j) {
        int unit = 0;
        if (str[j] >= '0' && str[j] <= '9') {
            switch (str[j + 1]) {
                case 'm': unit = 1000; break;
                case 'c': unit = 100; break;
                case 'x': unit = 10; break;
                case 'i': unit = 1; break;
                default: unit = 0; break;
            }
            num += (str[j] - '0') * unit;
            ++j;
        } else {
            switch (str[j]) {
                case 'm': unit = 1000; break;
                case 'c': unit = 100; break;
                case 'x': unit = 10; break;
                case 'i': unit = 1; break;
                default: unit = 0; break;
            }
            num += unit;
        }
    }
    return num;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int transform(const char *str)
{
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    int32_t contrib_buf[256];
    int buf_count = 0;

    for (int j = 0; str[j] != '\0'; ++j) {
        unsigned char ch = (unsigned char)str[j];
        int digit = (ch >= (unsigned char)'0' && ch <= (unsigned char)'9');
        unsigned char unit_ch = digit ? (unsigned char)str[j + 1] : ch;

        int unit;
        switch (unit_ch) {
            case 'm': unit = 1000; break;
            case 'c': unit = 100; break;
            case 'x': unit = 10; break;
            case 'i': unit = 1; break;
            default: unit = 0; break;
        }

        int contrib = unit;
        if (digit) {
            contrib = (int)(ch - (unsigned char)'0') * unit;
            ++j;
        }

        contrib_buf[buf_count++] = (int32_t)contrib;

        if (buf_count == 256) {
            int i = 0;
            while (i < 256) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(256 - i));
                vint32m1_t v = __riscv_vle32_v_i32m1(contrib_buf + i, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
                i += (int)vl;
            }
            buf_count = 0;
        }
    }

    int i = 0;
    while (i < buf_count) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(buf_count - i));
        vint32m1_t v = __riscv_vle32_v_i32m1(contrib_buf + i, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
        i += (int)vl;
    }

    vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vres = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    return (int)__riscv_vmv_x_s_i32m1_i32(vres);
}

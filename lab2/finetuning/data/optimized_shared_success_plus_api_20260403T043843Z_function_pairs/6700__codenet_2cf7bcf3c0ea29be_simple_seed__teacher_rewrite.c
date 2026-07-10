/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6700
 * Dataset record id: teacher::codenet_2cf7bcf3c0ea29be_simple_seed::grounded_direct_v1
 * sample_id: codenet_2cf7bcf3c0ea29be_simple_seed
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
int parse_digit_unit_sum(const char *str, const char *unit, const int *mul) {
    int i, count, ret;
    count = ret = 0;
    for (i = 0; str[i] != '\0'; i++) {
        if (str[i] >= '0' && str[i] <= '9') {
            while (unit[count] != '\0' && str[i + 1] != unit[count]) {
                count++;
            }
            if (unit[count] == '\0') {
                break;
            }
            ret += (str[i++] - '0') * mul[count++];
        }
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int parse_digit_unit_sum(const char *str, const char *unit, const int *mul)
{
    int i, count;
    int len = 0;
    int pcount = 0;

    count = 0;

    while (str[len] != '\0') {
        len++;
    }

    int32_t products[(len > 0) ? len : 1];

    for (i = 0; str[i] != '\0'; i++) {
        unsigned char c = (unsigned char)str[i];
        if (c >= (unsigned char)'0' && c <= (unsigned char)'9') {
            while (unit[count] != '\0' && str[i + 1] != unit[count]) {
                count++;
            }
            if (unit[count] == '\0') {
                break;
            }
            products[pcount++] = (int32_t)((int)(c - (unsigned char)'0') * mul[count]);
            count++;
            i++;
        }
    }

    if (pcount == 0) {
        return 0;
    }

    size_t vl0 = __riscv_vsetvl_e32m1((size_t)pcount);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl0);

    size_t off = 0;
    while (off < (size_t)pcount) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)pcount - off);
        vint32m1_t v = __riscv_vle32_v_i32m1(products + off, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
        off += vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl0);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl0);
    int32_t sum = __riscv_vmv_x_s_i32m1_i32(vred);
    return (int)sum;
}

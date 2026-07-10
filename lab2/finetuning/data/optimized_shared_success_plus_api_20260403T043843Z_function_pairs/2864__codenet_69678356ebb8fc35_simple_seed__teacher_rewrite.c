/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2864
 * Dataset record id: teacher::codenet_69678356ebb8fc35_simple_seed::grounded_direct_v1
 * sample_id: codenet_69678356ebb8fc35_simple_seed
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
int to_int(const char *s){
    int p = 0;
    int res = 0;
    while (s[p] != '\0') {
        int count = 1;
        if (s[p] >= '0' && s[p] <= '9') {
            count = s[p] - '0';
            p++;
        }
        if (s[p] == '\0') {
            break;
        }
        int unit = 0;
        switch (s[p]) {
            case 'm': unit = 1000; break;
            case 'c': unit = 100; break;
            case 'x': unit = 10; break;
            case 'i': unit = 1; break;
            default: unit = 0; break;
        }
        res += count * unit;
        p++;
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int to_int(const char *s)
{
    int p = 0;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)64);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
    int32_t buf[64];
    size_t bn = 0;

    while (s[p] != '\0') {
        int count = 1;
        unsigned char ch = (unsigned char)s[p];
        if (ch >= (unsigned char)'0' && ch <= (unsigned char)'9') {
            count = (int)(ch - (unsigned char)'0');
            p++;
        }

        if (s[p] == '\0') {
            break;
        }

        unsigned char u = (unsigned char)s[p];
        int unit = 0;
        switch (u) {
            case 'm': unit = 1000; break;
            case 'c': unit = 100; break;
            case 'x': unit = 10; break;
            case 'i': unit = 1; break;
            default: unit = 0; break;
        }

        buf[bn++] = (int32_t)(count * unit);
        p++;

        if (bn == vlmax) {
            size_t vl = __riscv_vsetvl_e32m1(vlmax);
            vint32m1_t v = __riscv_vle32_v_i32m1(buf, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
            bn = 0;
        }
    }

    if (bn != 0) {
        size_t vl = __riscv_vsetvl_e32m1(bn);
        vint32m1_t v = __riscv_vle32_v_i32m1(buf, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
    }

    size_t vl = __riscv_vsetvl_e32m1(vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t r = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);

    int32_t res32 = 0;
    size_t vl1 = __riscv_vsetvl_e32m1((size_t)1);
    __riscv_vse32_v_i32m1(&res32, r, vl1);
    return (int)res32;
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6358
 * Dataset record id: teacher::codenet_746fe0c2ae99bc57_simple_seed::skeleton_first_v1
 * sample_id: codenet_746fe0c2ae99bc57_simple_seed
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
int parse_compact_value(const char *s) {
    int res = 0, tmp = 1;
    for (unsigned int i = 0; s[i] != '\0'; ++i) {
        if (s[i] >= '0' && s[i] <= '9') {
            tmp = s[i] - '0';
        } else {
            if (s[i] == 'm') {
                res += tmp * 1000;
            } else if (s[i] == 'c') {
                res += tmp * 100;
            } else if (s[i] == 'x') {
                res += tmp * 10;
            } else {
                res += tmp;
            }
            tmp = 1;
        }
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int parse_compact_value(const char *s)
{
    size_t delim_count = 0;
    for (size_t i = 0; s[i] != '\0'; ++i) {
        unsigned char ch = (unsigned char)s[i];
        if (!(ch >= (unsigned char)'0' && ch <= (unsigned char)'9')) {
            ++delim_count;
        }
    }
    if (delim_count == 0) {
        return 0;
    }

    int32_t dm[delim_count];
    int32_t dc[delim_count];
    int32_t dx[delim_count];
    int32_t dother[delim_count];

    int tmp = 1;
    size_t k = 0;
    for (size_t i = 0; s[i] != '\0'; ++i) {
        unsigned char ch = (unsigned char)s[i];
        if (ch >= (unsigned char)'0' && ch <= (unsigned char)'9') {
            tmp = (int)(ch - (unsigned char)'0');
        } else {
            dm[k] = 0;
            dc[k] = 0;
            dx[k] = 0;
            dother[k] = 0;

            if (ch == (unsigned char)'m') {
                dm[k] = (int32_t)tmp;
            } else if (ch == (unsigned char)'c') {
                dc[k] = (int32_t)tmp;
            } else if (ch == (unsigned char)'x') {
                dx[k] = (int32_t)tmp;
            } else {
                dother[k] = (int32_t)tmp;
            }

            ++k;
            tmp = 1;
        }
    }

    int32_t sum_m = 0, sum_c = 0, sum_x = 0, sum_o = 0;

    {
        const int32_t *p = dm;
        size_t n = k;
        size_t vlmax = __riscv_vsetvl_e32m1(n);
        vint32m1_t acc = __riscv_vmv_v_x_i32m1(0, vlmax);
        while (n >= vlmax) {
            vint32m1_t v = __riscv_vle32_v_i32m1(p, vlmax);
            acc = __riscv_vadd_vv_i32m1(acc, v, vlmax);
            p += vlmax;
            n -= vlmax;
        }
        vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t r = __riscv_vredsum_vs_i32m1_i32m1(acc, z, vlmax);
        sum_m = __riscv_vmv_x_s_i32m1_i32(r);
        for (size_t i = 0; i < n; ++i) {
            sum_m += p[i];
        }
    }
    {
        const int32_t *p = dc;
        size_t n = k;
        size_t vlmax = __riscv_vsetvl_e32m1(n);
        vint32m1_t acc = __riscv_vmv_v_x_i32m1(0, vlmax);
        while (n >= vlmax) {
            vint32m1_t v = __riscv_vle32_v_i32m1(p, vlmax);
            acc = __riscv_vadd_vv_i32m1(acc, v, vlmax);
            p += vlmax;
            n -= vlmax;
        }
        vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t r = __riscv_vredsum_vs_i32m1_i32m1(acc, z, vlmax);
        sum_c = __riscv_vmv_x_s_i32m1_i32(r);
        for (size_t i = 0; i < n; ++i) {
            sum_c += p[i];
        }
    }
    {
        const int32_t *p = dx;
        size_t n = k;
        size_t vlmax = __riscv_vsetvl_e32m1(n);
        vint32m1_t acc = __riscv_vmv_v_x_i32m1(0, vlmax);
        while (n >= vlmax) {
            vint32m1_t v = __riscv_vle32_v_i32m1(p, vlmax);
            acc = __riscv_vadd_vv_i32m1(acc, v, vlmax);
            p += vlmax;
            n -= vlmax;
        }
        vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t r = __riscv_vredsum_vs_i32m1_i32m1(acc, z, vlmax);
        sum_x = __riscv_vmv_x_s_i32m1_i32(r);
        for (size_t i = 0; i < n; ++i) {
            sum_x += p[i];
        }
    }
    {
        const int32_t *p = dother;
        size_t n = k;
        size_t vlmax = __riscv_vsetvl_e32m1(n);
        vint32m1_t acc = __riscv_vmv_v_x_i32m1(0, vlmax);
        while (n >= vlmax) {
            vint32m1_t v = __riscv_vle32_v_i32m1(p, vlmax);
            acc = __riscv_vadd_vv_i32m1(acc, v, vlmax);
            p += vlmax;
            n -= vlmax;
        }
        vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t r = __riscv_vredsum_vs_i32m1_i32m1(acc, z, vlmax);
        sum_o = __riscv_vmv_x_s_i32m1_i32(r);
        for (size_t i = 0; i < n; ++i) {
            sum_o += p[i];
        }
    }

    int res = 0;
    res += (int)(sum_m * 1000);
    res += (int)(sum_c * 100);
    res += (int)(sum_x * 10);
    res += (int)sum_o;
    return res;
}

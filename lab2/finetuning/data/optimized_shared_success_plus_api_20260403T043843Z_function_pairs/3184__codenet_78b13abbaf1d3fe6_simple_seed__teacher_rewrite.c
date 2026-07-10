/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3184
 * Dataset record id: teacher::codenet_78b13abbaf1d3fe6_simple_seed::grounded_direct_v1
 * sample_id: codenet_78b13abbaf1d3fe6_simple_seed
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
int cnv(const char *str, const int M[256]) {
    int res = 0;
    char prev = '.';
    for (int i = 0; str[i] != '\0'; ++i) {
        unsigned char c = (unsigned char)str[i];
        int v = M[c];
        if (v != 0) {
            int a = 1;
            if (prev >= '0' && prev <= '9') {
                a = prev - '0';
            }
            res += v * a;
        }
        prev = str[i];
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int cnv(const char *str, const int M[256])
{
    char prev = '.';
    int i = 0;

    size_t vlmax = __riscv_vsetvl_e32m1(256);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    while (str[i] != '\0') {
        int32_t buf[256];
        size_t count = 0;

        for (; count < vlmax && str[i] != '\0'; ++count, ++i) {
            unsigned char c = (unsigned char)str[i];
            int v = M[c];
            int a = 1;
            if (prev >= '0' && prev <= '9') {
                a = (int)(prev - '0');
            }
            buf[count] = (int32_t)(v != 0 ? v * a : 0);
            prev = str[i];
        }

        size_t vl = __riscv_vsetvl_e32m1(count);
        vint32m1_t vbuf = __riscv_vle32_v_i32m1(buf, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vbuf, vl);
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int32_t total;
    size_t vl1 = __riscv_vsetvl_e32m1(1);
    __riscv_vse32_v_i32m1(&total, vred, vl1);
    return (int)total;
}

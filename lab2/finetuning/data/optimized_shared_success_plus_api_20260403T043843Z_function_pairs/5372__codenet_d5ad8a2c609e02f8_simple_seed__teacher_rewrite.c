/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5372
 * Dataset record id: teacher::codenet_d5ad8a2c609e02f8_simple_seed::grounded_direct_v1
 * sample_id: codenet_d5ad8a2c609e02f8_simple_seed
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
int toInt(const char *a) {
    int ret = 0;
    for (int i = 0; a[i] != '\0'; ) {
        int num = 1;
        char c = a[i];
        if (c >= '0' && c <= '9' && a[i + 1] != '\0') {
            num = c - '0';
            c = a[i + 1];
            i += 2;
        } else {
            i += 1;
        }
        ret += num * ((c == 'm') * 1000 + (c == 'c') * 100 + (c == 'x') * 10 + (c == 'i'));
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int toInt(const char *a)
{
    enum { CHUNK = 256 };
    int32_t terms[CHUNK];
    size_t term_count = 0;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)CHUNK);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; a[i] != '\0';) {
        int num = 1;
        char c = a[i];

        if (c >= '0' && c <= '9' && a[i + 1] != '\0') {
            num = (int)(c - '0');
            c = a[i + 1];
            i += 2;
        } else {
            i += 1;
        }

        int mult = 0;
        if (c == 'm') {
            mult = 1000;
        } else if (c == 'c') {
            mult = 100;
        } else if (c == 'x') {
            mult = 10;
        } else if (c == 'i') {
            mult = 1;
        }

        terms[term_count++] = (int32_t)(num * mult);

        if (term_count == vlmax) {
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)terms, vlmax);
            vacc = __riscv_vadd_vv_i32m1(vacc, v, vlmax);
            term_count = 0;
        }
    }

    if (term_count) {
        size_t vl = __riscv_vsetvl_e32m1(term_count);
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)terms, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    return (int)__riscv_vmv_x_s_i32m1_i32(red);
}

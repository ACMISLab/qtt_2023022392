/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5590
 * Dataset record id: teacher::codenet_e04cfe607480f735_simple_seed::grounded_direct_v1
 * sample_id: codenet_e04cfe607480f735_simple_seed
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
int get(const char *a) {
    int ans = 0;
    for (int i = 0; a[i] != '\0'; ) {
        int mul = 1;
        char symbol = a[i];
        if (symbol >= '2' && symbol <= '9' && a[i + 1] != '\0') {
            mul = symbol - '0';
            symbol = a[i + 1];
            i += 2;
        } else {
            ++i;
        }
        int unit = 0;
        switch (symbol) {
            case 'i': unit = 1; break;
            case 'x': unit = 10; break;
            case 'c': unit = 100; break;
            case 'm': unit = 1000; break;
            default: unit = 0; break;
        }
        ans += mul * unit;
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int get(const char *a)
{
    if (a[0] == '\0') {
        return 0;
    }

    size_t len = 0;
    while (a[len] != '\0') {
        ++len;
    }

    int32_t vals[len];
    size_t n = 0;

    for (size_t i = 0; a[i] != '\0'; ) {
        int mul = 1;
        char symbol = a[i];

        if (symbol >= '2' && symbol <= '9' && a[i + 1] != '\0') {
            mul = (int)(symbol - '0');
            symbol = a[i + 1];
            i += 2;
        } else {
            ++i;
        }

        int unit;
        switch (symbol) {
            case 'i': unit = 1; break;
            case 'x': unit = 10; break;
            case 'c': unit = 100; break;
            case 'm': unit = 1000; break;
            default: unit = 0; break;
        }

        vals[n++] = (int32_t)(mul * unit);
    }

    if (n == 0) {
        return 0;
    }

    size_t idx = 0;
    size_t vlmax = __riscv_vsetvl_e32m1(n);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    while (idx < n) {
        size_t vl = __riscv_vsetvl_e32m1(n - idx);
        vint32m1_t v = __riscv_vle32_v_i32m1(vals + idx, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
        idx += vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t v_sum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int32_t out_buf[1];
    size_t vl1 = __riscv_vsetvl_e32m1((size_t)1);
    __riscv_vse32_v_i32m1(out_buf, v_sum, vl1);
    return (int)out_buf[0];
}

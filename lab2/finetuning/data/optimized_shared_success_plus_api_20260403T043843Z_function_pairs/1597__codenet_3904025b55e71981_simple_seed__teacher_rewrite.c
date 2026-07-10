/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1597
 * Dataset record id: teacher::codenet_3904025b55e71981_simple_seed::grounded_direct_v1
 * sample_id: codenet_3904025b55e71981_simple_seed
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
int in(char c[]) {
    int i, a = 1, sum = 0;
    for (i = 0; c[i] != '\0'; ++i) {
        if (c[i] == 'm') {
            sum += a * 1000;
            a = 1;
        } else if (c[i] == 'c') {
            sum += a * 100;
            a = 1;
        } else if (c[i] == 'x') {
            sum += a * 10;
            a = 1;
        } else if (c[i] == 'i') {
            sum += a;
            a = 1;
        } else {
            a = (int)(c[i] - '0');
        }
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int in(char c[])
{
    int n = 0;
    while (c[n] != '\0') {
        ++n;
    }
    if (n == 0) {
        return 0;
    }

    int32_t contrib[n];
    int a = 1;

    for (int i = 0; i < n; ++i) {
        char ch = c[i];
        if (ch == 'm') {
            contrib[i] = (int32_t)(a * 1000);
            a = 1;
        } else if (ch == 'c') {
            contrib[i] = (int32_t)(a * 100);
            a = 1;
        } else if (ch == 'x') {
            contrib[i] = (int32_t)(a * 10);
            a = 1;
        } else if (ch == 'i') {
            contrib[i] = (int32_t)a;
            a = 1;
        } else {
            contrib[i] = 0;
            a = (int)(ch - '0');
        }
    }

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

    size_t i = 0;
    while (i < (size_t)n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)n - i);
        vint32m1_t v = __riscv_vle32_v_i32m1(contrib + i, vl);
        vsum = __riscv_vadd_vv_i32m1_tu(vsum, vsum, v, vl);
        i += vl;
    }

    vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t r = __riscv_vredsum_vs_i32m1_i32m1(vsum, z, vlmax);
    int32_t sum = 0;
    __riscv_vse32_v_i32m1(&sum, r, 1);
    return (int)sum;
}

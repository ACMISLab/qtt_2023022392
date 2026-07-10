/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1782
 * Dataset record id: teacher::codenet_3fec56b9037680d3_simple_seed::grounded_direct_v1
 * sample_id: codenet_3fec56b9037680d3_simple_seed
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
int mcxi_to_int(const char *s, int n) {
    int m = 1, res = 0;
    for (int i = 0; i < n; ++i) {
        char c = s[i];
        if (c == 'm') { res += m * 1000; m = 1; }
        else if (c == 'c') { res += m * 100; m = 1; }
        else if (c == 'x') { res += m * 10; m = 1; }
        else if (c == 'i') { res += m; m = 1; }
        else { m = c - '0'; }
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int mcxi_to_int(const char *s, int n)
{
    if (n <= 0) return 0;

    int32_t contrib[n];
    for (int i = 0; i < n; ++i) {
        char c = s[i];
        int32_t val = 0;
        if (c == 'm') val = 1000;
        else if (c == 'c') val = 100;
        else if (c == 'x') val = 10;
        else if (c == 'i') val = 1;

        if (val != 0) {
            int32_t mult = 1;
            if (i > 0) {
                char p = s[i - 1];
                if (p >= '0' && p <= '9') mult = (int32_t)(p - '0');
            }
            contrib[i] = mult * val;
        } else {
            contrib[i] = 0;
        }
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t v = __riscv_vle32_v_i32m1(contrib + i, vl);
        vsum = __riscv_vadd_vv_i32m1(vsum, v, vl);
        i += (int)vl;
    }

    vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t r = __riscv_vredsum_vs_i32m1_i32m1(vsum, z, vlmax);
    int32_t res;
    size_t vl1 = __riscv_vsetvl_e32m1(1);
    __riscv_vse32_v_i32m1(&res, r, vl1);
    return (int)res;
}

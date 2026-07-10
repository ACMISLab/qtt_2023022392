/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1427
 * Dataset record id: teacher::codenet_3358ee8de735df00_simple_seed::grounded_direct_v1
 * sample_id: codenet_3358ee8de735df00_simple_seed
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
char *simple_seed_int_to_string(int n, int L, char *restrict out) {
    int pow = 1;
    for (int i = 0; i < L - 1; ++i) {
        pow *= 10;
    }
    for (int i = 0; pow; pow /= 10, ++i) {
        out[i] = (char)('0' + n / pow);
        n %= pow;
    }
    out[L] = '\0';
    return out;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
char *simple_seed_int_to_string(int n, int L, char *restrict out)
{
    int pow = 1;
    for (int i = 0; i < L - 1; ++i) {
        pow *= 10;
    }

    if (L <= 0) {
        int p = pow;
        int nn = n;
        for (int i = 0; p; p /= 10, ++i) {
            out[i] = (char)('0' + nn / p);
            nn %= p;
        }
        out[L] = '\0';
        return out;
    }

    int32_t tmp[(size_t)L];
    int p = pow;
    int nn = n;
    for (int i = 0; p; p /= 10, ++i) {
        tmp[i] = (int32_t)(nn / p);
        nn %= p;
    }

    int i = 0;
    while (i < L) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(L - i));
        vint32m1_t v = __riscv_vle32_v_i32m1(tmp + i, vl);
        v = __riscv_vadd_vx_i32m1(v, (int32_t)'0', vl);
        __riscv_vse32_v_i32m1(tmp + i, v, vl);
        i += (int)vl;
    }

    for (int j = 0; j < L; ++j) {
        out[j] = (char)tmp[j];
    }
    out[L] = '\0';
    return out;
}

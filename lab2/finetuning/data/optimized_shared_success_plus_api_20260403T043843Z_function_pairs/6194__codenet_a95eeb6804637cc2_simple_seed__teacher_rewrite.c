/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6194
 * Dataset record id: teacher::codenet_a95eeb6804637cc2_simple_seed::whitelist_strict_v1
 * sample_id: codenet_a95eeb6804637cc2_simple_seed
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
char *to_MCXI(int n, char *s) {
    const char *f = "ixcm";
    int len = 0;
    int p = 1;

    for (int i = 0; i <= 3; ++i) {
        int a = (n % (p * 10)) / p;
        if (a >= 1) {
            s[len++] = f[i];
        }
        if (a >= 2) {
            s[len++] = (char)('0' + a);
        }
        p *= 10;
    }

    for (int l = 0, r = len - 1; l < r; ++l, --r) {
        char t = s[l];
        s[l] = s[r];
        s[r] = t;
    }

    s[len] = '\0';
    return s;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
char * to_MCXI(int n, char *s)
{
    const char *f = "ixcm";
    int len = 0;
    int p = 1;

    int32_t digits32[4];
    for (int i = 0; i <= 3; ++i) {
        digits32[i] = (int32_t)((n % (p * 10)) / p);
        p *= 10;
    }

    int32_t ascii32[4];
    {
        size_t vl = __riscv_vsetvl_e32m1(4);
        vint32m1_t vd = __riscv_vle32_v_i32m1(digits32, vl);
        vd = __riscv_vadd_vx_i32m1(vd, (int32_t)'0', vl);
        __riscv_vse32_v_i32m1(ascii32, vd, vl);
    }

    for (int i = 3; i >= 0; --i) {
        int a = (int)digits32[i];
        if (a >= 2) {
            s[len++] = (char)ascii32[i];
        }
        if (a >= 1) {
            s[len++] = f[i];
        }
    }

    s[len] = '\0';
    return s;
}

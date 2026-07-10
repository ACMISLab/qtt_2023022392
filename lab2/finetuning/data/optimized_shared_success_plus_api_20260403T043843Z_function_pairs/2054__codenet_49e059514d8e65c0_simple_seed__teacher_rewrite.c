/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2054
 * Dataset record id: teacher::codenet_49e059514d8e65c0_simple_seed::grounded_direct_v1
 * sample_id: codenet_49e059514d8e65c0_simple_seed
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
char *encode_mcxi(int a, char *res) {
    const char *u = "mcxi";
    int b = 1000;
    int p = 0;

    for (int i = 0; i < 4; ++i) {
        int k = (a / b) % 10;
        if (k > 1) {
            res[p++] = (char)('0' + k);
        }
        if (k) {
            res[p++] = u[i];
        }
        b /= 10;
    }

    res[p] = '\0';
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
char * encode_mcxi(int a, char *res)
{
    const char *u = "mcxi";

    int k0 = (a / 1000) % 10;
    int k1 = (a / 100) % 10;
    int k2 = (a / 10) % 10;
    int k3 = a % 10;

    int32_t ks[4] = {(int32_t)k0, (int32_t)k1, (int32_t)k2, (int32_t)k3};

    int32_t digit_codes[4];
    for (int i = 0; i < 4; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(4 - i));
        vint32m1_t vk = __riscv_vle32_v_i32m1(ks + i, vl);
        vint32m1_t vd = __riscv_vadd_vx_i32m1(vk, 48, vl);
        __riscv_vse32_v_i32m1(digit_codes + i, vd, vl);
        i += (int)vl;
    }

    int p = 0;

    if (k0 > 1) res[p++] = (char)digit_codes[0];
    if (k0) res[p++] = u[0];

    if (k1 > 1) res[p++] = (char)digit_codes[1];
    if (k1) res[p++] = u[1];

    if (k2 > 1) res[p++] = (char)digit_codes[2];
    if (k2) res[p++] = u[2];

    if (k3 > 1) res[p++] = (char)digit_codes[3];
    if (k3) res[p++] = u[3];

    res[p] = '\0';
    return res;
}

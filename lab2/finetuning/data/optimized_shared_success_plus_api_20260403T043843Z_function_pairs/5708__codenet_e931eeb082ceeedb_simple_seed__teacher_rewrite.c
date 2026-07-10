/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5708
 * Dataset record id: teacher::codenet_e931eeb082ceeedb_simple_seed::grounded_direct_v1
 * sample_id: codenet_e931eeb082ceeedb_simple_seed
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
int toint(const char *restrict s, int L) {
    int ret = 0;
    for (int i = 0; i < L; ++i) {
        ret = 10 * ret + (s[i] - '0');
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int toint(const char *restrict s, int L)
{
    if (L <= 0) {
        return 0;
    }

    int32_t weights[L];
    weights[L - 1] = 1;
    for (int i = L - 2; i >= 0; --i) {
        weights[i] = weights[i + 1] * 10;
    }

    size_t vl = __riscv_vsetvl_e32m1((size_t)L);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);

    int i = 0;
    int vec_n = L - (L % (int)vl);
    for (; i < vec_n; i += (int)vl) {
        vint8mf4_t vch = __riscv_vle8_v_i8mf4((const int8_t *)(s + i), vl);
        vint32m1_t vdig = __riscv_vsext_vf4_i32m1(vch, vl);
        vdig = __riscv_vsub_vx_i32m1(vdig, (int32_t)'0', vl);

        vint32m1_t vw = __riscv_vle32_v_i32m1((const int32_t *)(weights + i), vl);
        vint32m1_t vprod = __riscv_vmul_vv_i32m1(vdig, vw, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vprod, vl);
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
    int ret = (int)__riscv_vmv_x_s_i32m1_i32(vsum);

    for (; i < L; ++i) {
        ret += ((int)s[i] - (int)'0') * (int)weights[i];
    }

    return ret;
}

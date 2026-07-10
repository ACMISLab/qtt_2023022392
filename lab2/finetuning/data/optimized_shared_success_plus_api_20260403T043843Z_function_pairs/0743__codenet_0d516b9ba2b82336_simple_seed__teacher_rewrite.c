/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0743
 * Dataset record id: teacher::codenet_0d516b9ba2b82336_simple_seed::grounded_direct_v1
 * sample_id: codenet_0d516b9ba2b82336_simple_seed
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
int update_ret_with_flip(int *s, int step, int c, int ret, int next_val) {
    for (int j = 0; j < c; j++) {
        s[step * c + j] = (s[step * c + j] + 1) % 2;
    }

    if (next_val > ret) {
        ret = next_val;
    }

    for (int j = 0; j < c; j++) {
        s[step * c + j] = (s[step * c + j] + 1) % 2;
    }

    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int update_ret_with_flip(int *s, int step, int c, int ret, int next_val)
{
    int base_idx = step * c;
    int32_t *base = (int32_t *)(s + base_idx);

    for (int j = 0; j < c; ) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(c - j));
        vint32m8_t v = __riscv_vle32_v_i32m8((const int32_t *)(base + j), vl);
        vint32m8_t t = __riscv_vadd_vx_i32m8(v, 1, vl);
        vint32m8_t lsb = __riscv_vand_vx_i32m8(t, 1, vl);
        vint32m8_t sign = __riscv_vsra_vx_i32m8(t, 31, vl);
        vint32m8_t out = __riscv_vsub_vv_i32m8(__riscv_vxor_vv_i32m8(lsb, sign, vl), sign, vl);
        __riscv_vse32_v_i32m8(base + j, out, vl);
        j += (int)vl;
    }

    if (next_val > ret) {
        ret = next_val;
    }

    for (int j = 0; j < c; ) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(c - j));
        vint32m8_t v = __riscv_vle32_v_i32m8((const int32_t *)(base + j), vl);
        vint32m8_t t = __riscv_vadd_vx_i32m8(v, 1, vl);
        vint32m8_t lsb = __riscv_vand_vx_i32m8(t, 1, vl);
        vint32m8_t sign = __riscv_vsra_vx_i32m8(t, 31, vl);
        vint32m8_t out = __riscv_vsub_vv_i32m8(__riscv_vxor_vv_i32m8(lsb, sign, vl), sign, vl);
        __riscv_vse32_v_i32m8(base + j, out, vl);
        j += (int)vl;
    }

    return ret;
}

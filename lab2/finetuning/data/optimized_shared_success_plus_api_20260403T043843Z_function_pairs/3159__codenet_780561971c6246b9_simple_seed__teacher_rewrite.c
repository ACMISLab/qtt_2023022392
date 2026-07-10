/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3159
 * Dataset record id: teacher::codenet_780561971c6246b9_simple_seed::grounded_direct_v1
 * sample_id: codenet_780561971c6246b9_simple_seed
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
int codenet_simple_seed_v2(int x, char *ret) {
    int i;
    int k = 0;
    int div = 1000;
    for (i = 3; i >= 0; --i) {
        int v = (x / div) % 10;
        if (v != 0) {
            if (v > 1) ret[k++] = (char)('0' + v);
            ret[k++] = "ixcm"[i];
        }
        div /= 10;
    }
    ret[k] = '\0';
    return k;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int codenet_simple_seed_v2(int x, char *ret)
{
    int digits[4];
    int div = 1000;

    for (int i = 3; i >= 0; --i) {
        digits[i] = (x / div) % 10;
        div /= 10;
    }

    size_t cnt_nz = 0;
    size_t cnt_gt1 = 0;
    size_t idx = 0;
    while (idx < 4) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(4 - idx));
        vint32m1_t vdig = __riscv_vle32_v_i32m1((const int32_t *)(digits + idx), vl);
        vbool32_t m_nz = __riscv_vmsne_vx_i32m1_b32(vdig, 0, vl);
        vbool32_t m_gt1 = __riscv_vmsgt_vx_i32m1_b32(vdig, 1, vl);
        cnt_nz += __riscv_vcpop_m_b32(m_nz, vl);
        cnt_gt1 += __riscv_vcpop_m_b32(m_gt1, vl);
        idx += vl;
    }
    int k = (int)(cnt_nz + cnt_gt1);

    int out = 0;
    for (int i = 3; i >= 0; --i) {
        int v = digits[i];
        if (v != 0) {
            if (v > 1) ret[out++] = (char)('0' + v);
            ret[out++] = "ixcm"[i];
        }
    }

    ret[out] = '\0';
    return k;
}

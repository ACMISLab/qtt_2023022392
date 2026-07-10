/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5796
 * Dataset record id: teacher::codenet_f1848f5bf5941521_simple_seed::grounded_direct_v1
 * sample_id: codenet_f1848f5bf5941521_simple_seed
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
int strings_equal_len(const char *restrict base, const char *restrict comp, int length1) {
    int length2 = 0;
    for (int i = 0; comp[i] != '\0'; ++i) {
        ++length2;
    }
    if (length1 != length2) {
        return 0;
    }

    int same = 1;
    for (int i = 0; i < length1; ++i) {
        same &= (base[i] == comp[i]);
    }
    return same;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int strings_equal_len(const char *restrict base, const char *restrict comp, int length1)
{
    int length2 = 0;
    for (int i = 0; comp[i] != '\0'; ++i) {
        ++length2;
    }
    if (length1 != length2) {
        return 0;
    }
    if (length1 == 0) {
        return 1;
    }

    const uint8_t *b = (const uint8_t *)base;
    const uint8_t *c = (const uint8_t *)comp;

    size_t vlmax = __riscv_vsetvl_e8m1((size_t)-1);
    const int vlmax_i = (int)vlmax;
    vuint8m1_t vacc = __riscv_vmv_v_x_u8m1(0, vlmax);

    int i = 0;
    for (; (i + vlmax_i) <= length1; i += vlmax_i) {
        size_t vl = vlmax;
        vuint8m1_t vb = __riscv_vle8_v_u8m1(b + i, vl);
        vuint8m1_t vc = __riscv_vle8_v_u8m1(c + i, vl);
        vuint8m1_t vx = __riscv_vxor_vv_u8m1(vb, vc, vl);
        vacc = __riscv_vor_vv_u8m1(vacc, vx, vl);
    }
    for (; i < length1; ++i) {
        if (b[i] != c[i]) {
            return 0;
        }
    }

    vuint8m1_t vinit = __riscv_vmv_v_x_u8m1(0, 1);
    vuint8m1_t vred = __riscv_vredor_vs_u8m1_u8m1(vacc, vinit, vlmax);
    uint8_t any = __riscv_vmv_x_s_u8m1_u8(vred);
    return any ? 0 : 1;
}

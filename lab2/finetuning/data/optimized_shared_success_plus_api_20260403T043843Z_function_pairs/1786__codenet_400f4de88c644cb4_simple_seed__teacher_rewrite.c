/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1786
 * Dataset record id: teacher::codenet_400f4de88c644cb4_simple_seed::grounded_direct_v1
 * sample_id: codenet_400f4de88c644cb4_simple_seed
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
char *build_ansstr(const char *restrict str, const char *restrict str2, char *restrict ansstr, int n) {
    for (int i = 0; i < n; ++i) {
        ansstr[i] = (char)((str[i] - str2[i]) + '0');
    }
    return ansstr;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
char * build_ansstr(const char *restrict str, const char *restrict str2, char *restrict ansstr, int n)
{
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(n - i));
        vint8m1_t va = __riscv_vle8_v_i8m1((const int8_t *)(str + i), vl);
        vint8m1_t vb = __riscv_vle8_v_i8m1((const int8_t *)(str2 + i), vl);
        vint8m1_t vc =
            __riscv_vadd_vx_i8m1(__riscv_vsub_vv_i8m1(va, vb, vl), (int8_t)'0', vl);
        __riscv_vse8_v_i8m1((int8_t *)(ansstr + i), vc, vl);
        i += (int)vl;
    }
    return ansstr;
}

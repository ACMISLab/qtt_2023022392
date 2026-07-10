/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7107
 * Dataset record id: teacher::codenet_d155076ef4ce68ae_simple_seed::grounded_direct_v1
 * sample_id: codenet_d155076ef4ce68ae_simple_seed
 * split: val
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
char *deco(int a, char *rls) {
    int tmp = 0;
    int i = 0;
    while (a >= 1000) {
        tmp++;
        a -= 1000;
    }
    if (tmp) {
        if (tmp != 1) {
            while (tmp > 0) {
                rls[i] = 'M';
                i++;
                tmp--;
            }
        } else {
            rls[i] = 'M';
            i++;
        }
    }
    rls[i] = '\0';
    return rls;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
char * deco(int a, char *rls)
{
    int tmp = (a >= 1000) ? (a / 1000) : 0;
    int i = 0;
    while (tmp > 0) {
        size_t vl = __riscv_vsetvl_e8m8((size_t)tmp);
        vuint8m8_t vfill = __riscv_vmv_v_x_u8m8((uint8_t)'M', vl);
        __riscv_vse8_v_u8m8((uint8_t *)rls + i, vfill, vl);
        i += (int)vl;
        tmp -= (int)vl;
    }

    rls[i] = '\0';
    return rls;
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2884
 * Dataset record id: teacher::codenet_6a34b0c33b89fc3e_simple_seed::grounded_direct_v1
 * sample_id: codenet_6a34b0c33b89fc3e_simple_seed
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
int split_prefix(const char *str, char c, char *res) {
    int i;
    for (i = 0; str[i] != '\0'; ++i) {
        if (str[i] == c) {
            break;
        } else {
            res[i] = str[i];
        }
    }
    res[i] = '\0';
    return i;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int split_prefix(const char *str, char c, char *res)
{
    int i;
    for (i = 0; str[i] != '\0'; ++i) {
        if (str[i] == c) break;
    }

    int copied = 0;
    while (copied < i) {
        size_t vl = __riscv_vsetvl_e8m8((size_t)(i - copied));
        vuint8m8_t v = __riscv_vle8_v_u8m8((const uint8_t *)(str + copied), vl);
        __riscv_vse8_v_u8m8((uint8_t *)(res + copied), v, vl);
        copied += (int)vl;
    }

    res[i] = '\0';
    return i;
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5022
 * Dataset record id: teacher::codenet_c4b4c44235ea2819_simple_seed::grounded_direct_v1
 * sample_id: codenet_c4b4c44235ea2819_simple_seed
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
int append_queue_to_string(const char *qu, int *q_size, char *str, int *str_len) {
    int size = *q_size;
    int i;
    for (i = 0; i < size; ++i) {
        str[*str_len] = qu[i];
        (*str_len)++;
    }
    *q_size = 0;
    return size;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int append_queue_to_string(const char *qu, int *q_size, char *str, int *str_len)
{
    int size = *q_size;
    if (size <= 0) {
        *q_size = 0;
        return size;
    }

    int len = *str_len;
    int i = 0;
    while (i < size) {
        size_t vl = __riscv_vsetvl_e8m8((size_t)(size - i));
        vuint8m8_t v = __riscv_vle8_v_u8m8((const uint8_t *)(const void *)(qu + i), vl);
        __riscv_vse8_v_u8m8((uint8_t *)(void *)(str + len + i), v, vl);
        i += (int)vl;
    }

    *str_len = len + size;
    *q_size = 0;
    return size;
}

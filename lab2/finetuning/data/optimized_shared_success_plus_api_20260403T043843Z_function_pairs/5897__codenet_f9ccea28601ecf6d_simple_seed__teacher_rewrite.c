/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5897
 * Dataset record id: teacher::codenet_f9ccea28601ecf6d_simple_seed::grounded_direct_v1
 * sample_id: codenet_f9ccea28601ecf6d_simple_seed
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
void fill_buttons(char *restrict button, int *restrict counts) {
    const char *s = "abcdefghijklmnopqrstuvwxyz";
    int k = 0;
    for (int i = 1; i <= 8; ++i) {
        int cnt = 3 + (i == 6) + (i == 8);
        counts[i] = cnt;
        for (int j = 0; j < cnt; ++j) {
            button[i * 4 + j] = s[k];
            ++k;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void fill_buttons(char *restrict button, int *restrict counts)
{
    const char *s = "abcdefghijklmnopqrstuvwxyz";
    int k = 0;
    for (int i = 1; i <= 8; ++i) {
        int cnt = 3 + (i == 6) + (i == 8);
        counts[i] = cnt;

        size_t vl = __riscv_vsetvl_e8m1((size_t)cnt);
        vuint8m1_t v = __riscv_vle8_v_u8m1((const uint8_t *)(s + k), vl);
        __riscv_vse8_v_u8m1((uint8_t *)(button + i * 4), v, vl);

        k += cnt;
    }
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1253
 * Dataset record id: teacher::codenet_2c8c11e9b2049357_simple_seed::grounded_direct_v1
 * sample_id: codenet_2c8c11e9b2049357_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: mat2d_int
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
void build_simple_keymap(char (*restrict key)[6], int *restrict key_len) {
    int index = 0;

    key[1][0] = '.';
    key[1][1] = ',';
    key[1][2] = '!';
    key[1][3] = '?';
    key[1][4] = ' ';
    key[1][5] = '\0';
    key_len[1] = 5;

    for (int i = 2; i <= 9; ++i) {
        int count = 3 + (i == 7 || i == 9);
        key_len[i] = count;
        for (int j = 0; j < count; ++j) {
            key[i][j] = (char)('a' + index);
            ++index;
        }
        key[i][count] = '\0';
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void build_simple_keymap(char (*restrict key)[6], int *restrict key_len)
{
    key[1][0] = '.';
    key[1][1] = ',';
    key[1][2] = '!';
    key[1][3] = '?';
    key[1][4] = ' ';
    key[1][5] = '\0';
    key_len[1] = 5;

    const uint8_t alphabet[26] = "abcdefghijklmnopqrstuvwxyz";
    int index = 0;
    for (int i = 2; i <= 9; ++i) {
        int count = 3 + (i == 7 || i == 9);
        key_len[i] = count;

        size_t vl = __riscv_vsetvl_e8m1((size_t)count);
        vuint8m1_t v = __riscv_vle8_v_u8m1(alphabet + index, vl);
        __riscv_vse8_v_u8m1((uint8_t *)key[i], v, vl);
        key[i][count] = '\0';
        index += count;
    }
}

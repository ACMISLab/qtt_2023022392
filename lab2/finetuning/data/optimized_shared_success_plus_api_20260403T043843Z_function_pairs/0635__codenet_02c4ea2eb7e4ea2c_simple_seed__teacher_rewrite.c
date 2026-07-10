/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0635
 * Dataset record id: teacher::codenet_02c4ea2eb7e4ea2c_simple_seed::grounded_direct_v1
 * sample_id: codenet_02c4ea2eb7e4ea2c_simple_seed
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
void Init(char key[restrict static 50], int key_len[restrict static 10]) {
    int index = 0;
    const int stride = 5;

    key_len[1] = 5;
    key[1 * stride + 0] = '.';
    key[1 * stride + 1] = ',';
    key[1 * stride + 2] = '!';
    key[1 * stride + 3] = '?';
    key[1 * stride + 4] = ' ';

    for (int i = 2; i <= 9; ++i) {
        int cnt = 3 + ((i == 7) || (i == 9));
        key_len[i] = cnt;
        for (int j = 0; j < cnt; ++j) {
            key[i * stride + j] = (char)('a' + index);
            ++index;
        }
    }

    key_len[0] = 1;
    key[0] = '_';
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void Init(char key[restrict static 50], int key_len[restrict static 10])
{
    const int stride = 5;

    key_len[1] = 5;
    key[1 * stride + 0] = '.';
    key[1 * stride + 1] = ',';
    key[1 * stride + 2] = '!';
    key[1 * stride + 3] = '?';
    key[1 * stride + 4] = ' ';

    for (int i = 2; i <= 9; ++i) {
        key_len[i] = 3 + ((i == 7) || (i == 9));
    }

    static const uint8_t pos[26] = { 10, 11, 12, 15, 16, 17, 20, 21, 22, 25, 26, 27, 30,
                                     31, 32, 35, 36, 37, 38, 40, 41, 42, 45, 46, 47, 48 };
    static const uint8_t letters[26] = { 'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i',
                                         'j', 'k', 'l', 'm', 'n', 'o', 'p', 'q', 'r',
                                         's', 't', 'u', 'v', 'w', 'x', 'y', 'z' };

    int p = 0;
    while (p < 26) {
        size_t vl = __riscv_vsetvl_e8m2((size_t)(26 - p));
        vuint8m2_t vpos = __riscv_vle8_v_u8m2(pos + p, vl);
        vuint8m2_t vval = __riscv_vle8_v_u8m2(letters + p, vl);
        __riscv_vsoxei8_v_u8m2((uint8_t *)key, vpos, vval, vl);
        p += (int)vl;
    }

    key_len[0] = 1;
    key[0] = '_';
}

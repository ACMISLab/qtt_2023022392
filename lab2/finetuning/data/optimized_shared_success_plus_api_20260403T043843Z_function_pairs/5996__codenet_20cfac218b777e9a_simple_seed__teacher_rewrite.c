/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5996
 * Dataset record id: teacher::codenet_20cfac218b777e9a_simple_seed::whitelist_strict_v1
 * sample_id: codenet_20cfac218b777e9a_simple_seed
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
void simple_seed(char *restrict row, int m, char *restrict les, int *restrict x, int *restrict y) {
    extern int atoi(const char *);

    les[m] = '\0';
    for (int a = 0; a < m - 1; ++a) {
        for (int b = a + 1; b < m; ++b) {
            char va = row[a];
            char vb = row[b];
            if (va < vb) {
                row[a] = vb;
                row[b] = va;
            }
        }
    }

    row[m] = '\0';
    for (int j = m - 1; j >= 0; --j) {
        les[j] = row[m - j - 1];
    }

    *x = atoi(row);
    *y = atoi(les);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed(char *restrict row, int m, char *restrict les, int *restrict x, int *restrict y)
{
int atoi(const char *);

    if (m <= 0) {
        if (m == 0) {
            row[0] = '\0';
            les[0] = '\0';
        }
        *x = atoi(row);
        *y = atoi(les);
        return;
    }

    int counts[256];
    for (int i = 0; i < 256; ++i) counts[i] = 0;

    for (int i = 0; i < m; ++i) {
        counts[(unsigned char)row[i]]++;
    }

    const int char_is_signed = ((char)-1 < 0);

    int pos_row = 0;
    {
        int starts[2], ends[2], steps[2], range_count;
        if (char_is_signed) {
            starts[0] = 127; ends[0] = 0;   steps[0] = -1;
            starts[1] = 255; ends[1] = 128; steps[1] = -1;
            range_count = 2;
        } else {
            starts[0] = 255; ends[0] = 0; steps[0] = -1;
            range_count = 1;
        }

        for (int r = 0; r < range_count; ++r) {
            for (int u = starts[r]; (steps[r] > 0) ? (u <= ends[r]) : (u >= ends[r]); u += steps[r]) {
                int remaining = counts[u];
                unsigned char byte = (unsigned char)u;

                while (remaining > 0) {
                    size_t vl = __riscv_vsetvl_e8m8((size_t)remaining);
                    vuint8m8_t v = __riscv_vmv_v_x_u8m8(byte, vl);
                    __riscv_vse8_v_u8m8((uint8_t *)(row + pos_row), v, vl);
                    pos_row += (int)vl;
                    remaining -= (int)vl;
                }
            }
        }
    }

    int pos_les = 0;
    {
        int starts[2], ends[2], steps[2], range_count;
        if (char_is_signed) {
            starts[0] = 128; ends[0] = 255; steps[0] = 1;
            starts[1] = 0;   ends[1] = 127; steps[1] = 1;
            range_count = 2;
        } else {
            starts[0] = 0; ends[0] = 255; steps[0] = 1;
            range_count = 1;
        }

        for (int r = 0; r < range_count; ++r) {
            for (int u = starts[r]; (steps[r] > 0) ? (u <= ends[r]) : (u >= ends[r]); u += steps[r]) {
                int remaining = counts[u];
                unsigned char byte = (unsigned char)u;

                while (remaining > 0) {
                    size_t vl = __riscv_vsetvl_e8m8((size_t)remaining);
                    vuint8m8_t v = __riscv_vmv_v_x_u8m8(byte, vl);
                    __riscv_vse8_v_u8m8((uint8_t *)(les + pos_les), v, vl);
                    pos_les += (int)vl;
                    remaining -= (int)vl;
                }
            }
        }
    }

    row[m] = '\0';
    les[m] = '\0';

    *x = atoi(row);
    *y = atoi(les);
}

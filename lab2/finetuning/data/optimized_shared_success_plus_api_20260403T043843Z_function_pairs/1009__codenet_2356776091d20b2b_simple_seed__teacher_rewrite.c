/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1009
 * Dataset record id: teacher::codenet_2356776091d20b2b_simple_seed::grounded_direct_v1
 * sample_id: codenet_2356776091d20b2b_simple_seed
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
void simple_seed(int h, int t[restrict static 10][5]) {
    int y;
    for (y = 0; y < 10 - h; ++y) {
        for (int j = 0; j < 5; ++j) {
            t[y][j] = 0;
        }
    }
    for (int i = 0; i < h; ++i) {
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed(int h, int t[restrict static 10][5])
{
    int rows = 10 - h;
    if (rows > 0) {
        unsigned char *p = (unsigned char *)t;
        const size_t row_bytes = (size_t)5 * sizeof(t[0][0]);

        for (int y = 0; y < rows; ++y) {
            unsigned char *row = p + (size_t)y * row_bytes;
            size_t remaining = row_bytes;

            while (remaining) {
                size_t vl = __riscv_vsetvl_e8m8(remaining);
                vuint8m8_t vz = __riscv_vmv_v_x_u8m8(0, vl);
                __riscv_vse8_v_u8m8((uint8_t *)row, vz, vl);
                row += vl;
                remaining -= vl;
            }
        }
    }
    for (int i = 0; i < h; ++i) {
    }
}

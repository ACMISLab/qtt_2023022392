/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3749
 * Dataset record id: teacher::codenet_902f0f08a601e7dc_simple_seed::grounded_direct_v1
 * sample_id: codenet_902f0f08a601e7dc_simple_seed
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
void simple_seed_fall(int H, int W, int field[restrict H][W], int y, int x) {
    if (field[y][x] != 0) {
        int first_block = H;
        for (int i = y + 1; i < H; ++i) {
            int occupied = (field[i][x] != 0);
            first_block = (first_block == H && occupied) ? i : first_block;
        }
        if (first_block - 1 > y) {
            field[first_block - 1][x] = field[y][x];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed_fall(int H, int W, int field[restrict H][W], int y, int x)
{
    int v = field[y][x];
    if (v == 0) {
        return;
    }

    int first_block = H;
    int i = y + 1;
    const ptrdiff_t stride = (ptrdiff_t)W * (ptrdiff_t)sizeof(field[0][0]);
    const int32_t *colp = (const int32_t *)&field[i][x];
    while (i < H) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(H - i));
        vint32m1_t vec = __riscv_vlse32_v_i32m1(colp, stride, vl);
        vbool32_t m = __riscv_vmsne_vx_i32m1_b32(vec, 0, vl);
        long first = __riscv_vfirst_m_b32(m, vl);
        if (first >= 0) {
            first_block = i + (int)first;
            break;
        }
        i += (int)vl;
        colp = (const int32_t *)((const char *)colp + (ptrdiff_t)vl * stride);
    }

    if (first_block - 1 > y) {
        field[first_block - 1][x] = v;
    }
}

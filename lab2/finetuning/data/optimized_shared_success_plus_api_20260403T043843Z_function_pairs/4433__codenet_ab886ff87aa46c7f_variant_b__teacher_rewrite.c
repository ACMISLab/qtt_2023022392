/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4433
 * Dataset record id: teacher::codenet_ab886ff87aa46c7f_variant_b::grounded_direct_v1
 * sample_id: codenet_ab886ff87aa46c7f_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
void propagate_stride_and_neighborhood(const int *grid, int rows, int cols, unsigned char *marked, int *score) {
    if (!grid || !marked || !score || rows <= 0 || cols <= 0) {
        return;
    }

    int total = rows * cols;
    for (int i = 0; i < total; ++i) {
        marked[i] = 0;
        score[i] = 0;
    }

    for (int r = 1; r < rows - 1; ++r) {
        for (int c = 1; c < cols - 1; ++c) {
            int idx = r * cols + c;
            int step = grid[idx];
            if (step < 2) {
                continue;
            }

            for (int x = c + step; x < cols; x += step) {
                marked[r * cols + x] = 1;
            }
            for (int y = r + step; y < rows; y += step) {
                marked[y * cols + c] = 1;
            }
        }
    }

    for (int r = 1; r < rows - 1; ++r) {
        for (int c = 1; c < cols - 1; ++c) {
            int acc = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int base = (r + dr) * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    acc += marked[base + (c + dc)];
                }
            }
            score[r * cols + c] = acc;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void propagate_stride_and_neighborhood(const int *grid, int rows, int cols, unsigned char *marked, int *score)
{
    if (!grid || !marked || !score || rows <= 0 || cols <= 0) {
        return;
    }

    int total = rows * cols;
    for (int i = 0; i < total;) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(total - i));
        vuint8m1_t z = __riscv_vmv_v_x_u8m1(0, vl);
        __riscv_vse8_v_u8m1(marked + i, z, vl);
        i += (int)vl;
    }

    for (int i = 0; i < total;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));
        vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(score + i, z, vl);
        i += (int)vl;
    }

    for (int r = 1; r < rows - 1; ++r) {
        for (int c = 1; c < cols - 1; ++c) {
            int idx = r * cols + c;
            int step = grid[idx];
            if (step < 2) {
                continue;
            }

            for (int x = c + step; x < cols; x += step) {
                marked[r * cols + x] = 1;
            }
            for (int y = r + step; y < rows; y += step) {
                marked[y * cols + c] = 1;
            }
        }
    }

    if (rows > 2 && cols > 2) {
        for (int r = 1; r < rows - 1; ++r) {
            const int up_base = (r - 1) * cols;
            const int mid_base = r * cols;
            const int dn_base = (r + 1) * cols;
            const int out_base = r * cols;

            int c = 1;
            const int end = cols - 1;
            while (c < end) {
                size_t vl = __riscv_vsetvl_e8m1((size_t)(end - c));

                const unsigned char *up = marked + up_base + (c - 1);
                const unsigned char *mid = marked + mid_base + (c - 1);
                const unsigned char *dn = marked + dn_base + (c - 1);

                vuint8m1_t up0 = __riscv_vle8_v_u8m1(up, vl);
                vuint8m1_t up1 = __riscv_vle8_v_u8m1(up + 1, vl);
                vuint8m1_t up2 = __riscv_vle8_v_u8m1(up + 2, vl);

                vuint8m1_t mid0 = __riscv_vle8_v_u8m1(mid, vl);
                vuint8m1_t mid1 = __riscv_vle8_v_u8m1(mid + 1, vl);
                vuint8m1_t mid2 = __riscv_vle8_v_u8m1(mid + 2, vl);

                vuint8m1_t dn0 = __riscv_vle8_v_u8m1(dn, vl);
                vuint8m1_t dn1 = __riscv_vle8_v_u8m1(dn + 1, vl);
                vuint8m1_t dn2 = __riscv_vle8_v_u8m1(dn + 2, vl);

                vuint16m2_t sum16 = __riscv_vwaddu_vv_u16m2(up0, up1, vl);
                sum16 = __riscv_vadd_vv_u16m2(sum16, __riscv_vzext_vf2_u16m2(up2, vl), vl);
                sum16 = __riscv_vadd_vv_u16m2(sum16, __riscv_vzext_vf2_u16m2(mid0, vl), vl);
                sum16 = __riscv_vadd_vv_u16m2(sum16, __riscv_vzext_vf2_u16m2(mid1, vl), vl);
                sum16 = __riscv_vadd_vv_u16m2(sum16, __riscv_vzext_vf2_u16m2(mid2, vl), vl);
                sum16 = __riscv_vadd_vv_u16m2(sum16, __riscv_vzext_vf2_u16m2(dn0, vl), vl);
                sum16 = __riscv_vadd_vv_u16m2(sum16, __riscv_vzext_vf2_u16m2(dn1, vl), vl);
                sum16 = __riscv_vadd_vv_u16m2(sum16, __riscv_vzext_vf2_u16m2(dn2, vl), vl);

                vuint32m4_t sum32 = __riscv_vzext_vf2_u32m4(sum16, vl);
                vint32m4_t out = __riscv_vreinterpret_v_u32m4_i32m4(sum32);
                __riscv_vse32_v_i32m4(score + out_base + c, out, vl);

                c += (int)vl;
            }
        }
    }
}

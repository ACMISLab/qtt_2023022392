/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5270
 * Dataset record id: teacher::codenet_d1894b85bd8bd970_variant_b::grounded_direct_v1
 * sample_id: codenet_d1894b85bd8bd970_variant_b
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
int count_duplicate_2x2_blocks(const int *matrix, int rows, int cols, unsigned char *block_flag) {
    int total = 0;
    int r, c, i, j;

    if (!matrix || !block_flag || rows <= 0 || cols <= 0) {
        return 0;
    }

    for (r = 0; r < rows; ++r) {
        for (c = 0; c < cols; ++c) {
            block_flag[r * cols + c] = 0;
        }
    }

    if (rows < 2 || cols < 2) {
        return 0;
    }

    for (r = 0; r < rows - 1; ++r) {
        for (c = 0; c < cols - 1; ++c) {
            int v[4];
            int duplicated = 0;
            int base = r * cols + c;

            v[0] = matrix[base];
            v[1] = matrix[base + 1];
            v[2] = matrix[base + cols];
            v[3] = matrix[base + cols + 1];

            for (i = 0; i < 3 && !duplicated; ++i) {
                for (j = i + 1; j < 4; ++j) {
                    if (v[i] == v[j]) {
                        duplicated = 1;
                        break;
                    }
                }
            }

            if (duplicated) {
                block_flag[base] = 1;
                ++total;
            }
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_duplicate_2x2_blocks(const int *matrix, int rows, int cols, unsigned char *block_flag)
{
    if (!matrix || !block_flag || rows <= 0 || cols <= 0) {
        return 0;
    }

    memset(block_flag, 0, (size_t)rows * (size_t)cols);

    if (rows < 2 || cols < 2) {
        return 0;
    }

    int total = 0;
    for (int r = 0; r < rows - 1; ++r) {
        const int32_t *row0 = (const int32_t *)(matrix + r * cols);
        const int32_t *row1 = (const int32_t *)(matrix + (r + 1) * cols);
        const int limit = cols - 1;
        unsigned char *flag_row = block_flag + (size_t)r * (size_t)cols;

        for (int c = 0; c < limit;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(limit - c));
            vint32m1_t va = __riscv_vle32_v_i32m1(row0 + c, vl);
            vint32m1_t vb = __riscv_vle32_v_i32m1(row0 + c + 1, vl);
            vint32m1_t vc = __riscv_vle32_v_i32m1(row1 + c, vl);
            vint32m1_t vd = __riscv_vle32_v_i32m1(row1 + c + 1, vl);

            vbool32_t mdup = __riscv_vmseq_vv_i32m1_b32(va, vb, vl);
            mdup = __riscv_vmor_mm_b32(mdup, __riscv_vmseq_vv_i32m1_b32(va, vc, vl), vl);
            mdup = __riscv_vmor_mm_b32(mdup, __riscv_vmseq_vv_i32m1_b32(va, vd, vl), vl);
            mdup = __riscv_vmor_mm_b32(mdup, __riscv_vmseq_vv_i32m1_b32(vb, vc, vl), vl);
            mdup = __riscv_vmor_mm_b32(mdup, __riscv_vmseq_vv_i32m1_b32(vb, vd, vl), vl);
            mdup = __riscv_vmor_mm_b32(mdup, __riscv_vmseq_vv_i32m1_b32(vc, vd, vl), vl);

            total += (int)__riscv_vcpop_m_b32(mdup, vl);

            vuint8mf4_t vflags = __riscv_vmv_v_x_u8mf4(0, vl);
            vflags = __riscv_vmerge_vxm_u8mf4(vflags, 1, mdup, vl);
            __riscv_vse8_v_u8mf4(flag_row + c, vflags, vl);

            c += (int)vl;
        }
    }

    return total;
}

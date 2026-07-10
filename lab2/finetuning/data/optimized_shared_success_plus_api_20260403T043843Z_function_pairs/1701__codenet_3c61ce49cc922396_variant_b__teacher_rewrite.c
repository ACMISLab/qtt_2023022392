/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1701
 * Dataset record id: teacher::codenet_3c61ce49cc922396_variant_b::grounded_direct_v1
 * sample_id: codenet_3c61ce49cc922396_variant_b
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
long long accumulate_block_energy(const int *mat, int rows, int cols, int step) {
    if (!mat || rows < 2 || cols < 2 || step <= 0) {
        return 0;
    }

    long long total = 0;
    for (int r = step; r <= rows - 2; r += step) {
        for (int c = step; c <= cols - 2; c += step) {
            int p00 = mat[r * cols + c];
            int p01 = mat[r * cols + (c + 1)];
            int p10 = mat[(r + 1) * cols + c];
            int p11 = mat[(r + 1) * cols + (c + 1)];

            int block_sum = p00 + p01 + p10 + p11;
            long long block_energy = (long long)block_sum * (long long)block_sum;

            int border_sum =
                mat[(r - 1) * cols + c] + mat[(r - 1) * cols + (c + 1)] +
                mat[(r + 2) * cols + c] + mat[(r + 2) * cols + (c + 1)] +
                mat[r * cols + (c - 1)] + mat[(r + 1) * cols + (c - 1)] +
                mat[r * cols + (c + 2)] + mat[(r + 1) * cols + (c + 2)];

            total += block_energy + (long long)border_sum * step;
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long accumulate_block_energy(const int *mat, int rows, int cols, int step)
{
    if (!mat || rows < 2 || cols < 2 || step <= 0) {
        return 0;
    }

    const ptrdiff_t byte_stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(int);

    const size_t vlmax = __riscv_vsetvl_e64m2((size_t)-1);
    vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vlmax);

    for (int r = step; r <= rows - 2; r += step) {
        const int c_first = step;
        const int c_last = cols - 2;
        if (c_first > c_last) {
            continue;
        }

        const int count = (c_last - c_first) / step + 1;
        for (int i = 0; i < count; ) {
            const size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
            const int c_base = c_first + i * step;

            const int *p_r0 = mat + r * cols + c_base;
            const int *p_r1 = mat + (r + 1) * cols + c_base;
            const int *p_top = mat + (r - 1) * cols + c_base;
            const int *p_bot = mat + (r + 2) * cols + c_base;
            const int *p_left0 = mat + r * cols + (c_base - 1);
            const int *p_left1 = mat + (r + 1) * cols + (c_base - 1);
            const int *p_right0 = mat + r * cols + (c_base + 2);
            const int *p_right1 = mat + (r + 1) * cols + (c_base + 2);

            const vint32m1_t p00 = __riscv_vlse32_v_i32m1((const int32_t *)p_r0, byte_stride, vl);
            const vint32m1_t p01 = __riscv_vlse32_v_i32m1((const int32_t *)(p_r0 + 1), byte_stride, vl);
            const vint32m1_t p10 = __riscv_vlse32_v_i32m1((const int32_t *)p_r1, byte_stride, vl);
            const vint32m1_t p11 = __riscv_vlse32_v_i32m1((const int32_t *)(p_r1 + 1), byte_stride, vl);

            vint32m1_t block_sum = __riscv_vadd_vv_i32m1(p00, p01, vl);
            block_sum = __riscv_vadd_vv_i32m1(block_sum, p10, vl);
            block_sum = __riscv_vadd_vv_i32m1(block_sum, p11, vl);

            const vint32m1_t top0 = __riscv_vlse32_v_i32m1((const int32_t *)p_top, byte_stride, vl);
            const vint32m1_t top1 = __riscv_vlse32_v_i32m1((const int32_t *)(p_top + 1), byte_stride, vl);
            const vint32m1_t bot0 = __riscv_vlse32_v_i32m1((const int32_t *)p_bot, byte_stride, vl);
            const vint32m1_t bot1 = __riscv_vlse32_v_i32m1((const int32_t *)(p_bot + 1), byte_stride, vl);
            const vint32m1_t left0 = __riscv_vlse32_v_i32m1((const int32_t *)p_left0, byte_stride, vl);
            const vint32m1_t left1 = __riscv_vlse32_v_i32m1((const int32_t *)p_left1, byte_stride, vl);
            const vint32m1_t right0 = __riscv_vlse32_v_i32m1((const int32_t *)p_right0, byte_stride, vl);
            const vint32m1_t right1 = __riscv_vlse32_v_i32m1((const int32_t *)p_right1, byte_stride, vl);

            vint32m1_t border_sum = __riscv_vadd_vv_i32m1(top0, top1, vl);
            border_sum = __riscv_vadd_vv_i32m1(border_sum, bot0, vl);
            border_sum = __riscv_vadd_vv_i32m1(border_sum, bot1, vl);
            border_sum = __riscv_vadd_vv_i32m1(border_sum, left0, vl);
            border_sum = __riscv_vadd_vv_i32m1(border_sum, left1, vl);
            border_sum = __riscv_vadd_vv_i32m1(border_sum, right0, vl);
            border_sum = __riscv_vadd_vv_i32m1(border_sum, right1, vl);

            const vint64m2_t block_sum64 = __riscv_vwadd_vx_i64m2(block_sum, 0, vl);
            const vint64m2_t energy = __riscv_vmul_vv_i64m2(block_sum64, block_sum64, vl);

            const vint64m2_t border64 = __riscv_vwadd_vx_i64m2(border_sum, 0, vl);
            const vint64m2_t border_term = __riscv_vmul_vx_i64m2(border64, (int64_t)step, vl);

            const vint64m2_t contrib = __riscv_vadd_vv_i64m2(energy, border_term, vl);
            vsum = __riscv_vadd_vv_i64m2(vsum, contrib, vl);

            i += (int)vl;
        }
    }

    const vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
    const vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vsum, vzero, vlmax);

    int64_t out[1];
    __riscv_vse64_v_i64m1(out, vred, 1);
    return (long long)out[0];
}

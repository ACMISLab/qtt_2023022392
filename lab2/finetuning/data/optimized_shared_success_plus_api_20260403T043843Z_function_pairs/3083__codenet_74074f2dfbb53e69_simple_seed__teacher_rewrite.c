/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3083
 * Dataset record id: teacher::codenet_74074f2dfbb53e69_simple_seed::grounded_direct_v1
 * sample_id: codenet_74074f2dfbb53e69_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int count_minority_bits_by_col(const unsigned char *grid, int rows, int cols) {
    int total = 0;
    for (int col = 0; col < cols; ++col) {
        int balance = 0;
        for (int row = 0; row < rows; ++row) {
            balance += grid[row * cols + col] ? 1 : -1;
        }
        total += balance < 0 ? (rows + balance) / 2 : (rows - balance) / 2;
    }
    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_minority_bits_by_col(const unsigned char *grid, int rows, int cols)
{
    if (rows <= 0 || cols <= 0) return 0;

    size_t rowsz = (size_t)rows;
    ptrdiff_t stride = (ptrdiff_t)cols;

    size_t vl = __riscv_vsetvl_e8m1(rowsz);
    vuint8m1_t vzero8 = __riscv_vmv_v_x_u8m1((uint8_t)0, vl);
    vuint32m1_t vzero32 = __riscv_vmv_v_x_u32m1((uint32_t)0, 1);

    int total = 0;
    for (int col = 0; col < cols; ++col) {
        vuint32m4_t vacc = __riscv_vmv_v_x_u32m4((uint32_t)0, vl);
        size_t row = 0;

        for (; row + vl <= rowsz; row += vl) {
            const uint8_t *base = (const uint8_t *)(grid + row * (size_t)cols + (size_t)col);
            vuint8m1_t v = __riscv_vlse8_v_u8m1(base, stride, vl);
            vbool8_t m = __riscv_vmsne_vx_u8m1_b8(v, (uint8_t)0, vl);
            vuint8m1_t vone = __riscv_vmerge_vxm_u8m1(vzero8, (uint8_t)1, m, vl);
            vuint32m4_t v32 = __riscv_vzext_vf4_u32m4(vone, vl);
            vacc = __riscv_vadd_vv_u32m4(vacc, v32, vl);
        }

        vuint32m1_t vred = __riscv_vredsum_vs_u32m4_u32m1(vacc, vzero32, vl);
        uint32_t ones = __riscv_vmv_x_s_u32m1_u32(vred);

        for (; row < rowsz; ++row) {
            ones += grid[row * (size_t)cols + (size_t)col] ? 1u : 0u;
        }

        int balance = ((int)ones << 1) - rows;
        total += (balance < 0) ? (rows + balance) / 2 : (rows - balance) / 2;
    }

    return total;
}

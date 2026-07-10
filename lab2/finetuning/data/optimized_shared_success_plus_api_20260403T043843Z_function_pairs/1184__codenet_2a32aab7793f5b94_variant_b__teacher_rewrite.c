/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1184
 * Dataset record id: teacher::codenet_2a32aab7793f5b94_variant_b::grounded_direct_v1
 * sample_id: codenet_2a32aab7793f5b94_variant_b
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
unsigned long long accumulate_strided_blocks(const unsigned int *matrix, int rows, int cols, int d) {
    if (matrix == 0 || rows <= 0 || cols <= 0 || d <= 0 || d > rows || d > cols) {
        return 0ULL;
    }

    unsigned long long acc = 0ULL;
    int last_r = rows - d;
    int last_c = cols - d;

    for (int r = 0; r <= last_r; r += d) {
        for (int c = 0; c <= last_c; c += d) {
            unsigned long long block_sum = 0ULL;
            for (int br = 0; br < d; ++br) {
                const unsigned int *row_ptr = matrix + (r + br) * cols + c;
                for (int bc = 0; bc < d; ++bc) {
                    block_sum += row_ptr[bc];
                }
            }
            acc += block_sum * (unsigned long long)d;
        }
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
unsigned long long accumulate_strided_blocks(const unsigned int *matrix, int rows, int cols, int d)
{
    if (matrix == 0 || rows <= 0 || cols <= 0 || d <= 0 || d > rows || d > cols) {
        return 0ULL;
    }

    unsigned long long acc = 0ULL;
    int last_r = rows - d;
    int last_c = cols - d;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)d);
    vuint64m1_t vzero = __riscv_vmv_v_x_u64m1(0, 1);

    for (int r = 0; r <= last_r; r += d) {
        for (int c = 0; c <= last_c; c += d) {
            vuint64m2_t vacc = __riscv_vmv_v_x_u64m2(0, vlmax);

            for (int br = 0; br < d; ++br) {
                const uint32_t *row_ptr = (const uint32_t *)(matrix + (r + br) * cols + c);
                int bc = 0;

                while (bc < d) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(d - bc));
                    vuint32m1_t v = __riscv_vle32_v_u32m1(row_ptr + bc, vl);
                    vuint64m2_t v64 = __riscv_vzext_vf2_u64m2(v, vl);
                    vacc = __riscv_vadd_vv_u64m2(vacc, v64, vl);

                    bc += (int)vl;
                }
            }

            vuint64m1_t vres = __riscv_vredsum_vs_u64m2_u64m1(vacc, vzero, vlmax);
            uint64_t block_sum = __riscv_vmv_x_s_u64m1_u64(vres);
            acc += (unsigned long long)block_sum * (unsigned long long)d;
        }
    }

    return acc;
}

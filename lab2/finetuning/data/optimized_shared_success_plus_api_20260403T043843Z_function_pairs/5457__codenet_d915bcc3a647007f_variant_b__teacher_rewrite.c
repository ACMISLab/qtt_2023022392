/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5457
 * Dataset record id: teacher::codenet_d915bcc3a647007f_variant_b::grounded_direct_v1
 * sample_id: codenet_d915bcc3a647007f_variant_b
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
long long accumulate_growing_block_metric(const int *matrix, int rows, int cols, int stride, int block_step) {
    if (matrix == 0 || rows <= 0 || cols <= 0 || stride < cols || block_step <= 0) {
        return 0;
    }

    long long total = 0;
    int block = block_step;

    while (block <= rows && block <= cols) {
        int r = 0;
        while (r + block <= rows) {
            int c = 0;
            while (c + block <= cols) {
                long long block_sum = 0;
                int i = 0;
                while (i < block) {
                    const int *row_ptr = matrix + (r + i) * stride + c;
                    int j = 0;
                    while (j < block) {
                        block_sum += row_ptr[j];
                        j++;
                    }
                    i++;
                }
                total += block_sum * (long long)(block + r + c);
                c += block;
            }
            r += block;
        }
        block += block_step;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long accumulate_growing_block_metric(const int *matrix, int rows, int cols, int stride, int block_step)
{
    if (matrix == 0 || rows <= 0 || cols <= 0 || stride < cols || block_step <= 0) {
        return 0;
    }

    long long total = 0;
    int block = block_step;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, 1);

    while (block <= rows && block <= cols) {
        int r = 0;
        while (r + block <= rows) {
            int c = 0;
            while (c + block <= cols) {
                long long block_sum = 0;
                int i = 0;
                while (i < block) {
                    const int *row_ptr = matrix + (r + i) * stride + c;
                    vint64m2_t vacc = __riscv_vwadd_vv_i64m2(vzero32, vzero32, vlmax);

                    for (int j = 0; j < block; j += (int)vlmax) {
                        size_t remaining = (size_t)(block - j);
                        vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, remaining, vlmax);

                        vint32m1_t v = __riscv_vle32_v_i32m1_m(m, row_ptr + j, vlmax);
                        v = __riscv_vmerge_vvm_i32m1(v, vzero32, m, vlmax);

                        vint64m2_t v64 = __riscv_vwadd_vv_i64m2(v, vzero32, vlmax);
                        vacc = __riscv_vadd_vv_i64m2(vacc, v64, vlmax);
                    }

                    vint64m1_t row_red = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero64, vlmax);
                    long row_sum = 0;
                    __riscv_vse64_v_i64m1(&row_sum, row_red, 1);
                    block_sum += (long long)row_sum;
                    i++;
                }

                total += block_sum * (long long)(block + r + c);
                c += block;
            }
            r += block;
        }
        block += block_step;
    }

    return total;
}

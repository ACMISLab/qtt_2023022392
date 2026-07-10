/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6544
 * Dataset record id: teacher::codenet_1f5db5efe88f349b_variant_b::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_1f5db5efe88f349b_variant_b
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
int count_block_corner_quadruples(const int *matrix, int rows, int cols, int stride, int target_sum) {
    int count = 0;
    int block_r, block_c, dr, dc;

    if (matrix == 0 || rows < 4 || cols < 4 || stride < cols) {
        return 0;
    }

    for (block_r = 0; block_r + 3 < rows; block_r += 2) {
        for (block_c = 0; block_c + 3 < cols; block_c += 2) {
            for (dr = 0; dr < 2; ++dr) {
                for (dc = 0; dc < 2; ++dc) {
                    int a = matrix[(block_r + dr) * stride + (block_c + dc)];
                    int b = matrix[(block_r + dr) * stride + (block_c + dc + 2)];
                    int c = matrix[(block_r + dr + 2) * stride + (block_c + dc)];
                    int d = matrix[(block_r + dr + 2) * stride + (block_c + dc + 2)];
                    if (a + b + c + d == target_sum) {
                        count += 1;
                    }
                }
            }
        }
    }

    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_block_corner_quadruples(const int *matrix, int rows, int cols, int stride, int target_sum)
{
    if (matrix == 0 || rows < 4 || cols < 4 || stride < cols) {
        return 0;
    }

    int col_blocks = ((cols - 4) / 2) + 1;
    ptrdiff_t byte_stride = (ptrdiff_t)(2 * (int)sizeof(int));
    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vuint32m1_t vacc = __riscv_vmv_v_x_u32m1(0, vlmax);

    for (int block_r = 0; block_r + 3 < rows; block_r += 2) {
        for (int dr = 0; dr < 2; ++dr) {
            const int *row_top = matrix + (block_r + dr) * stride;
            const int *row_bottom = matrix + (block_r + dr + 2) * stride;

            for (int dc = 0; dc < 2; ++dc) {
                const int *src_a = row_top + dc;
                const int *src_b = row_top + dc + 2;
                const int *src_c = row_bottom + dc;
                const int *src_d = row_bottom + dc + 2;

                for (int i = 0; i < col_blocks;) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(col_blocks - i));

                    vint32m1_t va = __riscv_vlse32_v_i32m1(src_a + 2 * i, byte_stride, vl);
                    vint32m1_t vb = __riscv_vlse32_v_i32m1(src_b + 2 * i, byte_stride, vl);
                    vint32m1_t vc = __riscv_vlse32_v_i32m1(src_c + 2 * i, byte_stride, vl);
                    vint32m1_t vd = __riscv_vlse32_v_i32m1(src_d + 2 * i, byte_stride, vl);

                    vint32m1_t vab = __riscv_vadd_vv_i32m1(va, vb, vl);
                    vint32m1_t vcd = __riscv_vadd_vv_i32m1(vc, vd, vl);
                    vint32m1_t vsum = __riscv_vadd_vv_i32m1(vab, vcd, vl);

                    vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vsum, target_sum, vl);
                    vuint32m1_t vmatch = __riscv_vmerge_vxm_u32m1(__riscv_vmv_v_x_u32m1(0, vl), 1, meq, vl);
                    vacc = __riscv_vadd_vv_u32m1(vacc, vmatch, vl);

                    i += (int)vl;
                }
            }
        }
    }

    vuint32m1_t vtot = __riscv_vredsum_vs_u32m1_u32m1(vacc, __riscv_vmv_v_x_u32m1(0, vlmax), vlmax);
    return (int)__riscv_vmv_x_s_u32m1_u32(vtot);
}

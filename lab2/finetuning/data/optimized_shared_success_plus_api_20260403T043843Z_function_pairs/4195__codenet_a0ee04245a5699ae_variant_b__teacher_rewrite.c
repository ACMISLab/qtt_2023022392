/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4195
 * Dataset record id: teacher::codenet_a0ee04245a5699ae_variant_b::grounded_direct_v1
 * sample_id: codenet_a0ee04245a5699ae_variant_b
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
int block_neighbor_accumulate(const int *matrix, int rows, int cols, int d) {
    if (matrix == 0 || rows < 3 || cols < 3 || d <= 0) {
        return 0;
    }

    int total = 0;
    for (int r = d; r <= rows - 1 - d; r += d) {
        for (int c = d; c <= cols - 1 - d; c += d) {
            int block_sum = 0;
            for (int rr = r - d; rr <= r + d; ++rr) {
                for (int cc = c - d; cc <= c + d; ++cc) {
                    int dr = rr - r;
                    int dc = cc - c;
                    int weight = dr * dr + dc * dc + 1;
                    block_sum += matrix[rr * cols + cc] * weight;
                }
            }
            total += block_sum;
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int block_neighbor_accumulate(const int *matrix, int rows, int cols, int d)
{
    if (matrix == 0 || rows < 3 || cols < 3 || d <= 0) {
        return 0;
    }

    int total = 0;
    const int window = 2 * d + 1;

    for (int r = d; r <= rows - 1 - d; r += d) {
        for (int c = d; c <= cols - 1 - d; c += d) {
            int32_t dc2[window];
            for (int k = 0; k < window; ++k) {
                int dc = k - d;
                dc2[k] = dc * dc;
            }

            size_t vl_acc = __riscv_vsetvl_e32m1((size_t)window);
            vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl_acc);

            for (int rr = r - d; rr <= r + d; ++rr) {
                const int dr = rr - r;
                const int base_w = dr * dr + 1;
                const int32_t *row = (const int32_t *)(matrix + rr * cols + (c - d));

                int processed = 0;
                while (processed < window) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(window - processed));
                    vint32m1_t vvals = __riscv_vle32_v_i32m1(row + processed, vl);
                    vint32m1_t vdc2 = __riscv_vle32_v_i32m1((const int32_t *)(dc2 + processed), vl);
                    vint32m1_t vweight = __riscv_vadd_vx_i32m1(vdc2, base_w, vl);
                    vint32m1_t vterm = __riscv_vmul_vv_i32m1(vvals, vweight, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vterm, vl);

                    processed += (int)vl;
                }
            }

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl_acc);
            vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vl_acc);
            int32_t red_buf[1];
            __riscv_vse32_v_i32m1(red_buf, vred, 1);
            total += red_buf[0];
        }
    }

    return total;
}

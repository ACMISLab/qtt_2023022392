/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0550
 * Dataset record id: teacher::codenet_128e1f7292a43fea_variant_a::grounded_direct_v1
 * sample_id: codenet_128e1f7292a43fea_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int update_column_score(const int *matrix, int rows, int cols, int col, int pivot, int *row_score)
{
    int kept_sum = 0;
    for (int r = 0, idx = col; r < rows; ++r, idx += cols) {
        int v = matrix[idx];
        if (v >= pivot) {
            row_score[r] += v - pivot;
            kept_sum += v;
        } else {
            row_score[r] -= pivot - v;
        }
    }
    return kept_sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int update_column_score(const int *matrix, int rows, int cols, int col, int pivot, int *row_score)
{
    int kept_sum = 0;
    size_t vl1 = __riscv_vsetvl_e32m1(1);
    ptrdiff_t byte_stride = (ptrdiff_t)cols * (ptrdiff_t)sizeof(int);

    int r = 0;
    while (r < rows) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(rows - r));
        const int *col_ptr = matrix + (ptrdiff_t)r * cols + col;

        vint32m1_t vv = __riscv_vlse32_v_i32m1(col_ptr, byte_stride, vl);

        vint32m1_t vscore = __riscv_vle32_v_i32m1(row_score + r, vl);
        vint32m1_t vdelta = __riscv_vadd_vx_i32m1(vv, -pivot, vl);
        vscore = __riscv_vadd_vv_i32m1(vscore, vdelta, vl);
        __riscv_vse32_v_i32m1(row_score + r, vscore, vl);

        vbool32_t mkeep = __riscv_vmsge_vx_i32m1_b32(vv, pivot, vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vkept = __riscv_vmerge_vvm_i32m1(vzero, vv, mkeep, vl);

        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vkept, vacc, vl);
        int partial[1];
        __riscv_vse32_v_i32m1(partial, vred, vl1);
        kept_sum += partial[0];

        r += (int)vl;
    }

    return kept_sum;
}

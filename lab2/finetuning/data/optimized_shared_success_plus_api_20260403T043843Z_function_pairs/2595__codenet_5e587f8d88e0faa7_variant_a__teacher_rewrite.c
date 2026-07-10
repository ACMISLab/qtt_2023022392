/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2595
 * Dataset record id: teacher::codenet_5e587f8d88e0faa7_variant_a::grounded_direct_v1
 * sample_id: codenet_5e587f8d88e0faa7_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
 * profile_bucket: vec1d_int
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
long long reduce_upper_edges_strided(const int *adj, int size, int invalid_value, int stride, int threshold, int *row_counts) {
    int step = stride > 0 ? stride : 1;
    long long total = 0;

    for (int i = 0; i < size; ++i) {
        int valid_in_row = 0;
        const int *row = adj + i * size;

        for (int j = i + 1; j < size; j += step) {
            int w = row[j];
            if (w < invalid_value) {
                if (w >= threshold) {
                    total += w;
                } else {
                    total += w / 2;
                }
                valid_in_row++;
            }
        }

        if (row_counts) {
            row_counts[i] = valid_in_row;
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long reduce_upper_edges_strided(const int *adj, int size, int invalid_value, int stride, int threshold, int *row_counts)
{
    int step = stride > 0 ? stride : 1;
    long long total = 0;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);

    for (int i = 0; i < size; ++i) {
        const int32_t *row = (const int32_t *)(adj + (long)i * size);
        int j = i + 1;

        vint64m2_t sum_acc = __riscv_vmv_v_x_i64m2(0, vlmax);
        vint32m1_t cnt_acc = __riscv_vmv_v_x_i32m1(0, vlmax);

        ptrdiff_t byte_stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(int32_t);

        while (j < size) {
            int remaining_steps = (size - j + step - 1) / step;
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining_steps);

            vint32m1_t w = __riscv_vlse32_v_i32m1(row + j, byte_stride, vl);

            vbool32_t m_valid = __riscv_vmslt_vx_i32m1_b32(w, invalid_value, vl);
            vbool32_t m_ge = __riscv_vmsge_vx_i32m1_b32(w, threshold, vl);

            vint32m1_t half = __riscv_vsra_vx_i32m1(w, 1, vl);
            vint32m1_t sign = __riscv_vsra_vx_i32m1(w, 31, vl);
            vint32m1_t lsb = __riscv_vand_vx_i32m1(w, 1, vl);
            vint32m1_t corr = __riscv_vand_vv_i32m1(sign, lsb, vl);
            half = __riscv_vadd_vv_i32m1(half, corr, vl);

            vint32m1_t sel = __riscv_vmerge_vvm_i32m1(half, w, m_ge, vl);
            vint32m1_t zero32 = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t contrib = __riscv_vmerge_vvm_i32m1(zero32, sel, m_valid, vl);

            vint32m1_t inc = __riscv_vmerge_vxm_i32m1(zero32, 1, m_valid, vl);
            cnt_acc = __riscv_vadd_vv_i32m1(cnt_acc, inc, vl);

            vint64m2_t contrib64 = __riscv_vsext_vf2_i64m2(contrib, vl);
            sum_acc = __riscv_vadd_vv_i64m2(sum_acc, contrib64, vl);

            j += (int)vl * step;
        }

        vint64m1_t red64 = __riscv_vredsum_vs_i64m2_i64m1(sum_acc, __riscv_vmv_v_x_i64m1(0, vlmax), vlmax);
        total += (long long)__riscv_vmv_x_s_i64m1_i64(red64);

        vint32m1_t red32 = __riscv_vredsum_vs_i32m1_i32m1(cnt_acc, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
        int valid_in_row = __riscv_vmv_x_s_i32m1_i32(red32);

        if (row_counts) {
            row_counts[i] = valid_in_row;
        }
    }

    return total;
}

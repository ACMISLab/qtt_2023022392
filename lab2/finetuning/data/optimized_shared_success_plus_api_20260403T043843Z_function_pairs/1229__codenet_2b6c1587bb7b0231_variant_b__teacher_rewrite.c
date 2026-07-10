/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1229
 * Dataset record id: teacher::codenet_2b6c1587bb7b0231_variant_b::grounded_direct_v1
 * sample_id: codenet_2b6c1587bb7b0231_variant_b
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
int unique_neighborhood_sum3x3(const int *src, int src_stride, int *dst, int dst_stride, int rows, int cols) {
    int unique_count = 0;

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            dst[r * dst_stride + c] = 0;
        }
    }

    for (int r = 1; r < rows - 1; ++r) {
        for (int c = 1; c < cols - 1; ++c) {
            int vals[9];
            int idx = 0;

            for (int dr = -1; dr <= 1; ++dr) {
                for (int dc = -1; dc <= 1; ++dc) {
                    vals[idx++] = src[(r + dr) * src_stride + (c + dc)];
                }
            }

            int all_unique = 1;
            for (int i = 0; i < 9 && all_unique; ++i) {
                for (int j = i + 1; j < 9; ++j) {
                    if (vals[i] == vals[j]) {
                        all_unique = 0;
                        break;
                    }
                }
            }

            if (all_unique) {
                int sum = 0;
                for (int k = 0; k < 9; ++k) {
                    sum += vals[k];
                }
                dst[r * dst_stride + c] = sum;
                unique_count++;
            }
        }
    }

    return unique_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int unique_neighborhood_sum3x3(const int *src, int src_stride, int *dst, int dst_stride, int rows, int cols)
{
    for (int r = 0; r < rows; ++r) {
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(dst + r * dst_stride + c), vzero, vl);
            c += (int)vl;
        }
    }

    if (rows <= 2 || cols <= 2) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int r = 1; r < rows - 1; ++r) {
        const int *row0 = src + (r - 1) * src_stride;
        const int *row1 = src + r * src_stride;
        const int *row2 = src + (r + 1) * src_stride;
        int *dst_row = dst + r * dst_stride;

        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

            vint32m1_t v00 = __riscv_vle32_v_i32m1((const int32_t *)(row0 + c - 1), vl);
            vint32m1_t v01 = __riscv_vle32_v_i32m1((const int32_t *)(row0 + c), vl);
            vint32m1_t v02 = __riscv_vle32_v_i32m1((const int32_t *)(row0 + c + 1), vl);
            vint32m1_t v10 = __riscv_vle32_v_i32m1((const int32_t *)(row1 + c - 1), vl);
            vint32m1_t v11 = __riscv_vle32_v_i32m1((const int32_t *)(row1 + c), vl);
            vint32m1_t v12 = __riscv_vle32_v_i32m1((const int32_t *)(row1 + c + 1), vl);
            vint32m1_t v20 = __riscv_vle32_v_i32m1((const int32_t *)(row2 + c - 1), vl);
            vint32m1_t v21 = __riscv_vle32_v_i32m1((const int32_t *)(row2 + c), vl);
            vint32m1_t v22 = __riscv_vle32_v_i32m1((const int32_t *)(row2 + c + 1), vl);

            vint32m1_t vsum = __riscv_vadd_vv_i32m1(v00, v01, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, v02, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, v10, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, v11, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, v12, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, v20, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, v21, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, v22, vl);

            vbool32_t dup = __riscv_vmseq_vv_i32m1_b32(v00, v01, vl);
            dup = __riscv_vmor_mm_b32(dup, __riscv_vmseq_vv_i32m1_b32(v00, v02, vl), vl);
            dup = __riscv_vmor_mm_b32(dup, __riscv_vmseq_vv_i32m1_b32(v00, v10, vl), vl);
            dup = __riscv_vmor_mm_b32(dup, __riscv_vmseq_vv_i32m1_b32(v00, v11, vl), vl);
            dup = __riscv_vmor_mm_b32(dup, __riscv_vmseq_vv_i32m1_b32(v00, v12, vl), vl);
            dup = __riscv_vmor_mm_b32(dup, __riscv_vmseq_vv_i32m1_b32(v00, v20, vl), vl);
            dup = __riscv_vmor_mm_b32(dup, __riscv_vmseq_vv_i32m1_b32(v00, v21, vl), vl);
            dup = __riscv_vmor_mm_b32(dup, __riscv_vmseq_vv_i32m1_b32(v00, v22, vl), vl);

            dup = __riscv_vmor_mm_b32(dup, __riscv_vmseq_vv_i32m1_b32(v01, v02, vl), vl);
            dup = __riscv_vmor_mm_b32(dup, __riscv_vmseq_vv_i32m1_b32(v01, v10, vl), vl);
            dup = __riscv_vmor_mm_b32(dup, __riscv_vmseq_vv_i32m1_b32(v01, v11, vl), vl);
            dup = __riscv_vmor_mm_b32(dup, __riscv_vmseq_vv_i32m1_b32(v01, v12, vl), vl);
            dup = __riscv_vmor_mm_b32(dup, __riscv_vmseq_vv_i32m1_b32(v01, v20, vl), vl);
            dup = __riscv_vmor_mm_b32(dup, __riscv_vmseq_vv_i32m1_b32(v01, v21, vl), vl);
            dup = __riscv_vmor_mm_b32(dup, __riscv_vmseq_vv_i32m1_b32(v01, v22, vl), vl);

            dup = __riscv_vmor_mm_b32(dup, __riscv_vmseq_vv_i32m1_b32(v02, v10, vl), vl);
            dup = __riscv_vmor_mm_b32(dup, __riscv_vmseq_vv_i32m1_b32(v02, v11, vl), vl);
            dup = __riscv_vmor_mm_b32(dup, __riscv_vmseq_vv_i32m1_b32(v02, v12, vl), vl);
            dup = __riscv_vmor_mm_b32(dup, __riscv_vmseq_vv_i32m1_b32(v02, v20, vl), vl);
            dup = __riscv_vmor_mm_b32(dup, __riscv_vmseq_vv_i32m1_b32(v02, v21, vl), vl);
            dup = __riscv_vmor_mm_b32(dup, __riscv_vmseq_vv_i32m1_b32(v02, v22, vl), vl);

            dup = __riscv_vmor_mm_b32(dup, __riscv_vmseq_vv_i32m1_b32(v10, v11, vl), vl);
            dup = __riscv_vmor_mm_b32(dup, __riscv_vmseq_vv_i32m1_b32(v10, v12, vl), vl);
            dup = __riscv_vmor_mm_b32(dup, __riscv_vmseq_vv_i32m1_b32(v10, v20, vl), vl);
            dup = __riscv_vmor_mm_b32(dup, __riscv_vmseq_vv_i32m1_b32(v10, v21, vl), vl);
            dup = __riscv_vmor_mm_b32(dup, __riscv_vmseq_vv_i32m1_b32(v10, v22, vl), vl);

            dup = __riscv_vmor_mm_b32(dup, __riscv_vmseq_vv_i32m1_b32(v11, v12, vl), vl);
            dup = __riscv_vmor_mm_b32(dup, __riscv_vmseq_vv_i32m1_b32(v11, v20, vl), vl);
            dup = __riscv_vmor_mm_b32(dup, __riscv_vmseq_vv_i32m1_b32(v11, v21, vl), vl);
            dup = __riscv_vmor_mm_b32(dup, __riscv_vmseq_vv_i32m1_b32(v11, v22, vl), vl);

            dup = __riscv_vmor_mm_b32(dup, __riscv_vmseq_vv_i32m1_b32(v12, v20, vl), vl);
            dup = __riscv_vmor_mm_b32(dup, __riscv_vmseq_vv_i32m1_b32(v12, v21, vl), vl);
            dup = __riscv_vmor_mm_b32(dup, __riscv_vmseq_vv_i32m1_b32(v12, v22, vl), vl);

            dup = __riscv_vmor_mm_b32(dup, __riscv_vmseq_vv_i32m1_b32(v20, v21, vl), vl);
            dup = __riscv_vmor_mm_b32(dup, __riscv_vmseq_vv_i32m1_b32(v20, v22, vl), vl);

            dup = __riscv_vmor_mm_b32(dup, __riscv_vmseq_vv_i32m1_b32(v21, v22, vl), vl);

            vbool32_t unique = __riscv_vmnot_m_b32(dup, vl);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vout = __riscv_vmerge_vvm_i32m1(vzero, vsum, unique, vl);
            __riscv_vse32_v_i32m1((int32_t *)(dst_row + c), vout, vl);

            vint32m1_t vincr = __riscv_vmerge_vxm_i32m1(vzero, 1, unique, vl);
            vcnt = __riscv_vadd_vv_i32m1(vcnt, vincr, vl);

            c += (int)vl;
        }
    }

    vint32m1_t vzero_red = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vcnt, vzero_red, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}

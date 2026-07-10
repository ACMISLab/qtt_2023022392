/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1218
 * Dataset record id: teacher::codenet_2b35252968a84049_variant_b::grounded_direct_v1
 * sample_id: codenet_2b35252968a84049_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
 * profile_bucket: mat2d_fp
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
void matrix_rowwise_extract_min(int rows, int cols, float *matrix, float *chosen_order) {
    if (rows <= 0 || cols <= 0 || matrix == 0 || chosen_order == 0) {
        return;
    }

    int r = 0;
    while (r < rows) {
        float *row = matrix + r * cols;
        float *out = chosen_order + r * cols;
        int active = cols;
        int write_pos = 0;

        while (active > 0) {
            int c = 1;
            int min_idx = 0;
            float min_val = row[0];

            while (c < active) {
                if (row[c] < min_val) {
                    min_val = row[c];
                    min_idx = c;
                }
                c++;
            }

            out[write_pos] = min_val;
            write_pos++;

            c = min_idx;
            while (c + 1 < active) {
                row[c] = row[c + 1];
                c++;
            }

            active--;
        }

        r++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void matrix_rowwise_extract_min(int rows, int cols, float *matrix, float *chosen_order)
{
    if (rows <= 0 || cols <= 0 || matrix == 0 || chosen_order == 0) {
        return;
    }

    int r = 0;
    while (r < rows) {
        float *row = matrix + r * cols;
        float *out = chosen_order + r * cols;
        int active = cols;
        int write_pos = 0;

        while (active > 0) {
            int min_idx = 0;
            float min_val = row[0];

            if (active > 1 && (min_val == min_val)) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)active);
                vfloat32m1_t best_v = __riscv_vle32_v_f32m1(row, vl);
                vuint32m1_t best_i = __riscv_vid_v_u32m1(vl);

                {
                    vbool32_t nan = __riscv_vmfne_vv_f32m1_b32(best_v, best_v, vl);
                    vfloat32m1_t inf_v = __riscv_vfmv_v_f_f32m1(__builtin_inff(), vl);
                    best_v = __riscv_vmerge_vvm_f32m1(best_v, inf_v, nan, vl);
                }

                int c = (int)vl;
                while (c + (int)vl <= active) {
                    vfloat32m1_t v = __riscv_vle32_v_f32m1(row + c, vl);
                    vuint32m1_t idx = __riscv_vid_v_u32m1(vl);
                    idx = __riscv_vadd_vx_u32m1(idx, (unsigned)c, vl);

                    vbool32_t nan = __riscv_vmfne_vv_f32m1_b32(v, v, vl);
                    vfloat32m1_t inf_v = __riscv_vfmv_v_f_f32m1(__builtin_inff(), vl);
                    v = __riscv_vmerge_vvm_f32m1(v, inf_v, nan, vl);

                    vbool32_t lt = __riscv_vmflt_vv_f32m1_b32(v, best_v, vl);
                    best_v = __riscv_vmerge_vvm_f32m1(best_v, v, lt, vl);
                    best_i = __riscv_vmerge_vvm_u32m1(best_i, idx, lt, vl);
                    c += (int)vl;
                }
                if (c < active) {
                    size_t vlt = __riscv_vsetvl_e32m1((size_t)(active - c));
                    vfloat32m1_t v = __riscv_vle32_v_f32m1(row + c, vlt);
                    vuint32m1_t idx = __riscv_vid_v_u32m1(vlt);
                    idx = __riscv_vadd_vx_u32m1(idx, (unsigned)c, vlt);

                    vbool32_t nan = __riscv_vmfne_vv_f32m1_b32(v, v, vlt);
                    vfloat32m1_t inf_v = __riscv_vfmv_v_f_f32m1(__builtin_inff(), vlt);
                    v = __riscv_vmerge_vvm_f32m1(v, inf_v, nan, vlt);

                    vbool32_t lt = __riscv_vmflt_vv_f32m1_b32(v, best_v, vlt);
                    best_v = __riscv_vmerge_vvm_f32m1(best_v, v, lt, vlt);
                    best_i = __riscv_vmerge_vvm_u32m1(best_i, idx, lt, vlt);
                }

                size_t red_vl = vl;
                for (size_t step = 1; step < red_vl; step <<= 1) {
                    vfloat32m1_t v2 = __riscv_vslidedown_vx_f32m1(best_v, step, red_vl);
                    vuint32m1_t i2 = __riscv_vslidedown_vx_u32m1(best_i, step, red_vl);

                    vuint32m1_t vid = __riscv_vid_v_u32m1(red_vl);
                    vbool32_t valid = __riscv_vmsltu_vx_u32m1_b32(vid, (unsigned)(red_vl - step), red_vl);

                    vbool32_t lt = __riscv_vmflt_vv_f32m1_b32(v2, best_v, red_vl);
                    vbool32_t eq = __riscv_vmfeq_vv_f32m1_b32(v2, best_v, red_vl);
                    vbool32_t lt_valid = __riscv_vmand_mm_b32(valid, lt, red_vl);

                    vbool32_t idx_lt = __riscv_vmsltu_vv_u32m1_b32(i2, best_i, red_vl);
                    vbool32_t tie = __riscv_vmand_mm_b32(valid, eq, red_vl);
                    vbool32_t tie_idx = __riscv_vmand_mm_b32(tie, idx_lt, red_vl);

                    best_v = __riscv_vmerge_vvm_f32m1(best_v, v2, lt_valid, red_vl);
                    best_i = __riscv_vmerge_vvm_u32m1(best_i, i2, lt_valid, red_vl);
                    best_v = __riscv_vmerge_vvm_f32m1(best_v, v2, tie_idx, red_vl);
                    best_i = __riscv_vmerge_vvm_u32m1(best_i, i2, tie_idx, red_vl);
                }

                min_idx = (int)__riscv_vmv_x_s_u32m1_u32(best_i);
                if (min_idx < 0) {
                    min_idx = 0;
                } else if (min_idx >= active) {
                    min_idx = active - 1;
                }
                min_val = row[min_idx];
            }

            out[write_pos] = min_val;
            write_pos++;

            {
                int remaining = active - min_idx - 1;
                int shifted = 0;
                while (shifted < remaining) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(remaining - shifted));
                    vfloat32m1_t v = __riscv_vle32_v_f32m1(row + min_idx + 1 + shifted, vl);
                    __riscv_vse32_v_f32m1(row + min_idx + shifted, v, vl);
                    shifted += (int)vl;
                }
            }

            active--;
        }

        r++;
    }
}

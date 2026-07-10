/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2124
 * Dataset record id: teacher::codenet_4cca980fa47701b0_variant_b::grounded_direct_v1
 * sample_id: codenet_4cca980fa47701b0_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
void checkerboard_neighborhood_smooth(const float *input, float *output, float *scratch, int rows, int cols, int passes) {
    if (!input || !output || !scratch || rows <= 0 || cols <= 0) {
        return;
    }

    int total = rows * cols;
    for (int i = 0; i < total; ++i) {
        output[i] = input[i];
    }

    if (rows < 3 || cols < 3 || passes <= 0) {
        return;
    }

    float *src = output;
    float *dst = scratch;

    for (int pass = 0; pass < passes; ++pass) {
        for (int phase = 0; phase < 2; ++phase) {
            for (int i = 0; i < total; ++i) {
                dst[i] = src[i];
            }

            for (int r = 1; r < rows - 1; ++r) {
                int row = r * cols;
                int up = row - cols;
                int down = row + cols;
                int c0 = 1 + ((phase + r) & 1);

                for (int c = c0; c < cols - 1; c += 2) {
                    int idx = row + c;
                    float center = src[idx];
                    float axial = src[up + c] + src[down + c] + src[idx - 1] + src[idx + 1];
                    float diag = src[up + c - 1] + src[up + c + 1] + src[down + c - 1] + src[down + c + 1];
                    dst[idx] = center * 0.30f + axial * 0.125f + diag * 0.05f;
                }
            }

            float *tmp = src;
            src = dst;
            dst = tmp;
        }
    }

    if (src != output) {
        for (int i = 0; i < total; ++i) {
            output[i] = src[i];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void checkerboard_neighborhood_smooth(const float *input, float *output, float *scratch, int rows, int cols, int passes)
{
    if (!input || !output || !scratch || rows <= 0 || cols <= 0) {
        return;
    }

    int total = rows * cols;
    for (int i = 0; i < total;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));
        vfloat32m1_t v = __riscv_vle32_v_f32m1(input + i, vl);
        __riscv_vse32_v_f32m1(output + i, v, vl);
        i += (int)vl;
    }

    if (rows < 3 || cols < 3 || passes <= 0) {
        return;
    }

    float *src = output;
    float *dst = scratch;
    const float w_center = 0.30f;
    const float w_axial = 0.125f;
    const float w_diag = 0.05f;

    for (int pass = 0; pass < passes; ++pass) {
        for (int phase = 0; phase < 2; ++phase) {
            for (int i = 0; i < total;) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));
                vfloat32m1_t v = __riscv_vle32_v_f32m1(src + i, vl);
                __riscv_vse32_v_f32m1(dst + i, v, vl);
                i += (int)vl;
            }

            for (int r = 1; r < rows - 1; ++r) {
                int row = r * cols;
                int up = row - cols;
                int down = row + cols;
                const unsigned desired_parity = (unsigned)(1 + ((phase + r) & 1)) & 1u;
                const int inner = cols - 2;
                float *dst_row = dst + row + 1;
                const float *src_row = src + row + 1;
                const float *src_up = src + up + 1;
                const float *src_down = src + down + 1;

                for (int off = 0; off < inner;) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(inner - off));

                    const float *p_center = src_row + off;
                    vfloat32m1_t center = __riscv_vle32_v_f32m1(p_center, vl);

                    vfloat32m1_t upc = __riscv_vle32_v_f32m1(src_up + off, vl);
                    vfloat32m1_t downc = __riscv_vle32_v_f32m1(src_down + off, vl);
                    vfloat32m1_t leftc = __riscv_vle32_v_f32m1(p_center - 1, vl);
                    vfloat32m1_t rightc = __riscv_vle32_v_f32m1(p_center + 1, vl);

                    vfloat32m1_t axial = __riscv_vfadd_vv_f32m1(upc, downc, vl);
                    axial = __riscv_vfadd_vv_f32m1(axial, leftc, vl);
                    axial = __riscv_vfadd_vv_f32m1(axial, rightc, vl);

                    vfloat32m1_t ul = __riscv_vle32_v_f32m1(src_up + off - 1, vl);
                    vfloat32m1_t ur = __riscv_vle32_v_f32m1(src_up + off + 1, vl);
                    vfloat32m1_t dl = __riscv_vle32_v_f32m1(src_down + off - 1, vl);
                    vfloat32m1_t dr = __riscv_vle32_v_f32m1(src_down + off + 1, vl);

                    vfloat32m1_t diag = __riscv_vfadd_vv_f32m1(ul, ur, vl);
                    diag = __riscv_vfadd_vv_f32m1(diag, dl, vl);
                    diag = __riscv_vfadd_vv_f32m1(diag, dr, vl);

                    vfloat32m1_t outv = __riscv_vfmul_vf_f32m1(center, w_center, vl);
                    outv = __riscv_vfmacc_vf_f32m1(outv, w_axial, axial, vl);
                    outv = __riscv_vfmacc_vf_f32m1(outv, w_diag, diag, vl);

                    vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                    vuint32m1_t c_idx = __riscv_vadd_vx_u32m1(vid, (unsigned)(off + 1), vl);
                    vuint32m1_t parity = __riscv_vand_vx_u32m1(c_idx, 1u, vl);
                    vbool32_t m = __riscv_vmseq_vx_u32m1_b32(parity, desired_parity, vl);
                    __riscv_vse32_v_f32m1_m(m, dst_row + off, outv, vl);

                    off += (int)vl;
                }
            }

            {
                float *tmp = src;
                src = dst;
                dst = tmp;
            }
        }
    }

    if (src != output) {
        for (int i = 0; i < total;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));
            vfloat32m1_t v = __riscv_vle32_v_f32m1(src + i, vl);
            __riscv_vse32_v_f32m1(output + i, v, vl);
            i += (int)vl;
        }
    }
}

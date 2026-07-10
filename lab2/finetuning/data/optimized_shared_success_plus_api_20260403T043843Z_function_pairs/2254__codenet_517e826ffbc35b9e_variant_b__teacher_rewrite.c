/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2254
 * Dataset record id: teacher::codenet_517e826ffbc35b9e_variant_b::grounded_direct_v1
 * sample_id: codenet_517e826ffbc35b9e_variant_b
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
int accumulate_grid_wave(const int *input, int rows, int cols, int *state)
{
    if (input == 0 || state == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    const int block = 8;
    for (int bi = 0; bi < rows; bi += block) {
        int i_end = bi + block;
        if (i_end > rows) {
            i_end = rows;
        }

        for (int bj = 0; bj < cols; bj += block) {
            int j_end = bj + block;
            if (j_end > cols) {
                j_end = cols;
            }

            for (int i = bi; i < i_end; ++i) {
                for (int j = bj; j < j_end; ++j) {
                    int idx = i * cols + j;
                    int base = input[idx];

                    if (i == 0 && j == 0) {
                        state[idx] = base;
                    } else if (i == 0) {
                        state[idx] = state[idx - 1] + base;
                    } else if (j == 0) {
                        state[idx] = state[idx - cols] + base;
                    } else {
                        int left = state[idx - 1];
                        int up = state[idx - cols];
                        int diag = state[idx - cols - 1];
                        state[idx] = base + left + up - (diag / 2);
                    }
                }
            }
        }
    }

    return state[(rows - 1) * cols + (cols - 1)];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_grid_wave(const int *input, int rows, int cols, int *state)
{
    if (input == 0 || state == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    const vbool32_t m_all = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)vlmax, vlmax);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < rows; ++i) {
        int row_off = i * cols;

        int running;
        if (i == 0) {
            running = input[row_off];
            state[row_off] = running;
        } else {
            running = state[row_off - cols] + input[row_off];
            state[row_off] = running;
        }

        int j = 1;

        while (j < cols) {
            const size_t remaining = (size_t)(cols - j);
            const vbool32_t m_active =
                (remaining >= vlmax) ? m_all : __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)remaining, vlmax);

            vint32m1_t vbase = __riscv_vle32_v_i32m1_m(m_active, (const int32_t *)(input + row_off + j), vlmax);
            vbase = __riscv_vmerge_vvm_i32m1(vzero, vbase, m_active, vlmax);

            vint32m1_t vinc;
            if (i == 0) {
                vinc = vbase;
            } else {
                vint32m1_t vup =
                    __riscv_vle32_v_i32m1_m(m_active, (const int32_t *)(state + row_off - cols + j), vlmax);
                vint32m1_t vdiag =
                    __riscv_vle32_v_i32m1_m(m_active, (const int32_t *)(state + row_off - cols + j - 1), vlmax);
                vup = __riscv_vmerge_vvm_i32m1(vzero, vup, m_active, vlmax);
                vdiag = __riscv_vmerge_vvm_i32m1(vzero, vdiag, m_active, vlmax);

                vint32m1_t vshr = __riscv_vsra_vx_i32m1(vdiag, 1, vlmax);
                vint32m1_t vodd = __riscv_vand_vx_i32m1(vdiag, 1, vlmax);
                vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(vdiag, 0, vlmax);
                vint32m1_t vcorr = __riscv_vmerge_vvm_i32m1(vzero, vodd, m_neg, vlmax);
                vint32m1_t vdiag_div2 = __riscv_vadd_vv_i32m1(vshr, vcorr, vlmax);

                vinc = __riscv_vadd_vv_i32m1(vbase, vup, vlmax);
                vinc = __riscv_vsub_vv_i32m1(vinc, vdiag_div2, vlmax);
            }

            vinc = __riscv_vmerge_vvm_i32m1(vzero, vinc, m_active, vlmax);

            vint32m1_t vpref = vinc;
            for (size_t off = 1; off < vlmax; off <<= 1) {
                vint32m1_t vshift = vzero;
                vshift = __riscv_vslideup_vx_i32m1(vshift, vpref, off, vlmax);
                vpref = __riscv_vadd_vv_i32m1(vpref, vshift, vlmax);
            }

            vint32m1_t vout = __riscv_vadd_vx_i32m1(vpref, (int32_t)running, vlmax);
            __riscv_vse32_v_i32m1_m(m_active, (int32_t *)(state + row_off + j), vout, vlmax);
            running = __riscv_vmv_x_s_i32m1_i32(
                __riscv_vslidedown_vx_i32m1(vout, (long)(vlmax - 1), vlmax));

            j += (int)vlmax;
        }
    }

    return state[(rows - 1) * cols + (cols - 1)];
}

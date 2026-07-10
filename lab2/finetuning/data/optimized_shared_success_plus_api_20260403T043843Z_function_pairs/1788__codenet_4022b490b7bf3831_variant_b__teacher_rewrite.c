/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1788
 * Dataset record id: teacher::codenet_4022b490b7bf3831_variant_b::grounded_direct_v1
 * sample_id: codenet_4022b490b7bf3831_variant_b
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
void find_min_window_sum(const float *x, int rows, int cols, int stride, int win_h, int win_w, int idx[2], float val[1]) {
    if (idx) {
        idx[0] = -1;
        idx[1] = -1;
    }
    if (val) {
        val[0] = 0.0f;
    }

    if (!x || !idx || !val) return;
    if (rows <= 0 || cols <= 0 || stride < cols) return;
    if (win_h <= 0 || win_w <= 0 || rows < win_h || cols < win_w) return;

    int initialized = 0;
    for (int r = 0; r <= rows - win_h; ++r) {
        for (int c = 0; c <= cols - win_w; ++c) {
            float acc = 0.0f;
            for (int wr = 0; wr < win_h; ++wr) {
                int base = (r + wr) * stride + c;
                for (int wc = 0; wc < win_w; ++wc) {
                    acc += x[base + wc];
                }
            }
            if (!initialized || acc < val[0]) {
                val[0] = acc;
                idx[0] = r;
                idx[1] = c;
                initialized = 1;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void find_min_window_sum(const float *x, int rows, int cols, int stride, int win_h, int win_w, int idx[2], float val[1]) {
    if (idx) {
        idx[0] = -1;
        idx[1] = -1;
    }
    if (val) {
        val[0] = 0.0f;
    }

    if (!x || !idx || !val) return;
    if (rows <= 0 || cols <= 0 || stride < cols) return;
    if (win_h <= 0 || win_w <= 0 || rows < win_h || cols < win_w) return;

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vuint32m1_t vseq = __riscv_vid_v_u32m1(vlmax);
    vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

    int initialized = 0;
    for (int r = 0; r <= rows - win_h; ++r) {
        for (int c = 0; c <= cols - win_w; ++c) {
            vfloat32m1_t vacc = vzero;
            for (int wr = 0; wr < win_h; ++wr) {
                const float *row_ptr = x + (r + wr) * stride + c;
                for (int wc = 0; wc < win_w; wc += (int)vlmax) {
                    int rem = win_w - wc;
                    vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vseq, (uint32_t)rem, vlmax);
                    vfloat32m1_t v = __riscv_vle32_v_f32m1_m(m, row_ptr + wc, vlmax);
                    v = __riscv_vmerge_vvm_f32m1(vzero, v, m, vlmax);
                    vacc = __riscv_vfadd_vv_f32m1(vacc, v, vlmax);
                }
            }
            vfloat32m1_t vsum = __riscv_vfredosum_vs_f32m1_f32m1(vacc, vzero, vlmax);
            float acc = __riscv_vfmv_f_s_f32m1_f32(vsum);
            if (!initialized || acc < val[0]) {
                val[0] = acc;
                idx[0] = r;
                idx[1] = c;
                initialized = 1;
            }
        }
    }
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5389
 * Dataset record id: teacher::codenet_d64257a6ce45f517_variant_a::grounded_direct_v1
 * sample_id: codenet_d64257a6ce45f517_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int stride_window_reduction(const int *input, int n, int stride, int window, int *output, int out_len) {
    if (input == 0 || output == 0 || n <= 0 || stride <= 0 || window <= 0 || out_len <= 0) {
        return 0;
    }

    int written = 0;
    int valid_count = 0;

    for (int start = 0; start < n && written < out_len; start += stride) {
        int rem = n - start;
        int acc = 0;

        for (int j = 0; j < window; ++j) {
            int base = rem - 1 - j;
            for (int k = 0; k < window; ++k) {
                int idx = base - k;
                if (idx >= 0 && idx < n) {
                    int v = *(input + idx);
                    if ((j + k) & 1) {
                        acc -= v;
                    } else {
                        acc += v;
                    }
                    if (v > 0) {
                        valid_count += 1;
                    }
                }
            }
        }

        if (acc > 0) {
            output[written] = acc;
        } else {
            output[written] = 0;
        }
        written += 1;
    }

    return valid_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_window_reduction(const int *input, int n, int stride, int window, int *output, int out_len)
{
    if (input == 0 || output == 0 || n <= 0 || stride <= 0 || window <= 0 || out_len <= 0) {
        return 0;
    }

    int written = 0;
    const ptrdiff_t neg_byte_stride = -(ptrdiff_t)sizeof(int);
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)window);
    vint32m1_t vpos_acc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int start = 0; start < n && written < out_len; start += stride) {
        int rem = n - start;
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        int j_end = window;
        if (j_end > rem) j_end = rem;
        for (int j = 0; j < j_end; ++j) {
            int base = rem - 1 - j;
            int count = window;
            int max_valid = base + 1;
            if (count > max_valid) count = max_valid;

            for (int k = 0; k < count; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(count - k));
                vint32m1_t vv = __riscv_vlse32_v_i32m1((const int32_t *)(input + (base - k)), neg_byte_stride, vl);

                vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                vuint32m1_t lane_par = __riscv_vand_vx_u32m1(vid, 1u, vl);
                unsigned basepar = (unsigned)((j + k) & 1);
                vbool32_t mplus = __riscv_vmseq_vx_u32m1_b32(lane_par, basepar, vl);
                vbool32_t mminus = __riscv_vmnot_m_b32(mplus, vl);

                vint32m1_t vneg = __riscv_vneg_v_i32m1(vv, vl);
                vint32m1_t vsigned = __riscv_vmerge_vvm_i32m1(vv, vneg, mminus, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, vsigned, vl);

                vbool32_t mpos = __riscv_vmsgt_vx_i32m1_b32(vv, 0, vl);
                vpos_acc = __riscv_vadd_vx_i32m1_m(mpos, vpos_acc, 1, vl);

                k += (int)vl;
            }
        }

        vint32m1_t vzero1 = __riscv_vmv_v_x_i32m1(0, 1);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero1, vlmax);
        int acc = 0;
        __riscv_vse32_v_i32m1((int32_t *)&acc, vred, 1);
        output[written] = (acc > 0) ? acc : 0;
        written += 1;
    }

    vint32m1_t vzero1 = __riscv_vmv_v_x_i32m1(0, 1);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vpos_acc, vzero1, vlmax);
    int valid_count = 0;
    __riscv_vse32_v_i32m1((int32_t *)&valid_count, vred, 1);
    return valid_count;
}

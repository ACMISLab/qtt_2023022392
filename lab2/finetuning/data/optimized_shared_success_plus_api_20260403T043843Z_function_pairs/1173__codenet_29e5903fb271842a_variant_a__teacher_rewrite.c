/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1173
 * Dataset record id: teacher::codenet_29e5903fb271842a_variant_a::grounded_direct_v1
 * sample_id: codenet_29e5903fb271842a_variant_a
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
int count_repeated_rows_with_stride(const int *data, int rows, int cols, int row_stride, int *appear) {
    int total_repeats = 0;

    for (int i = 0; i < rows; ++i) {
        const int *current = data + i * row_stride;
        int repeats_for_i = 0;

        for (int l = 0; l < i; ++l) {
            const int *prev = data + l * row_stride;
            int all_equal = 1;
            int diff_reduction = 0;

            for (int m = 0; m < cols; ++m) {
                int d = current[m] - prev[m];
                if (d != 0) {
                    all_equal = 0;
                }
                diff_reduction += (m & 1) ? -d : d;
            }

            if (all_equal) {
                repeats_for_i += 1;
            } else if (cols > 1 && diff_reduction == 0) {
                repeats_for_i += 1;
            }
        }

        appear[i] += repeats_for_i;
        total_repeats += repeats_for_i;
    }

    return total_repeats;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_repeated_rows_with_stride(const int *data, int rows, int cols, int row_stride, int *appear)
{
    int total_repeats = 0;
    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)((cols > 0) ? cols : 1));
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    const vuint32m1_t vparity = __riscv_vand_vx_u32m1(vid, 1u, vlmax);
    const vbool32_t modd = __riscv_vmseq_vx_u32m1_b32(vparity, 1u, vlmax);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vsign_even = __riscv_vmv_v_x_i32m1(1, vlmax);
    vsign_even = __riscv_vmerge_vxm_i32m1(vsign_even, -1, modd, vlmax);
    const vint32m1_t vsign_odd = __riscv_vneg_v_i32m1(vsign_even, vlmax);

    for (int i = 0; i < rows; ++i) {
        const int *current = data + i * row_stride;
        int repeats_for_i = 0;

        for (int l = 0; l < i; ++l) {
            const int *prev = data + l * row_stride;
            vbool32_t any_diff = __riscv_vmclr_m_b32(vlmax);
            vint32m1_t vdiff_acc = vzero;
            int m = 0;

            while (m < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - m));
                vint32m1_t vcur = __riscv_vle32_v_i32m1((const int32_t *)(current + m), vl);
                vint32m1_t vprev = __riscv_vle32_v_i32m1((const int32_t *)(prev + m), vl);
                vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vcur, vprev, vl);

                vbool32_t m_nz = __riscv_vmsne_vx_i32m1_b32(vdiff, 0, vl);
                any_diff = __riscv_vmor_mm_b32(any_diff, m_nz, vl);

                const vint32m1_t vsign = ((m & 1) != 0) ? vsign_odd : vsign_even;
                vint32m1_t vcontrib = __riscv_vmul_vv_i32m1(vdiff, vsign, vl);
                vdiff_acc = __riscv_vadd_vv_i32m1(vdiff_acc, vcontrib, vl);

                m += (int)vl;
            }

            (void)__riscv_vsetvl_e32m1(vlmax);
            const int all_equal = (__riscv_vfirst_m_b32(any_diff, vlmax) < 0);
            if (all_equal) {
                repeats_for_i += 1;
            } else if (cols > 1) {
                vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vdiff_acc, vzero, vlmax);
                const int diff_reduction = __riscv_vmv_x_s_i32m1_i32(red);
                if (diff_reduction == 0) {
                    repeats_for_i += 1;
                }
            }
        }

        appear[i] += repeats_for_i;
        total_repeats += repeats_for_i;
    }

    return total_repeats;
}

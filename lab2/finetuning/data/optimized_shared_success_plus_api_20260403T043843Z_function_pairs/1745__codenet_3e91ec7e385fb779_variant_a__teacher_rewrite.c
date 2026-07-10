/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1745
 * Dataset record id: teacher::codenet_3e91ec7e385fb779_variant_a::grounded_direct_v1
 * sample_id: codenet_3e91ec7e385fb779_variant_a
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
int transform_with_shifted_reduction(const int *a, int *dst, int n, int m, int s, int t) {
    if (n <= 0) {
        return 0;
    }

    int updated = 0;
    int start = m < 0 ? 0 : m;
    if (start >= n) {
        return 0;
    }

    if (t == s) {
        int reduce = 0;
        for (int i = 0; i < n; ++i) {
            int v = a[i];
            reduce += v;
            if (v == t) {
                dst[i] += v;
                ++updated;
            } else if (v > t) {
                dst[i] -= (v - t);
            }
        }
        dst[start] += reduce;
    } else {
        const int *shift = a + 1;
        for (int i = start; i + 1 < n; i += 2) {
            int mix0 = shift[i] + t + i;
            if (mix0 > dst[i]) {
                dst[i] = mix0;
                ++updated;
            } else {
                dst[i] -= (mix0 & 1);
            }

            if (i + 1 < n - 1) {
                int mix1 = shift[i + 1] + t + i + 1;
                if (mix1 > dst[i + 1]) {
                    dst[i + 1] = mix1;
                    ++updated;
                } else {
                    dst[i + 1] -= (mix1 & 1);
                }
            }
        }
    }

    return updated;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int transform_with_shifted_reduction(const int *a, int *dst, int n, int m, int s, int t)
{
    if (n <= 0) {
        return 0;
    }

    int updated = 0;
    int start = m < 0 ? 0 : m;
    if (start >= n) {
        return 0;
    }

    if (t == s) {
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
        vint32m1_t vsum_acc = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vcnt_acc = __riscv_vmv_v_x_i32m1(0, vlmax);

        int i = 0;
        while (i < n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            vint32m1_t va = __riscv_vle32_v_i32m1(a + i, vl);
            vint32m1_t vdst = __riscv_vle32_v_i32m1(dst + i, vl);

            vsum_acc = __riscv_vadd_vv_i32m1(vsum_acc, va, vl);

            vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(va, t, vl);
            vcnt_acc = __riscv_vadd_vx_i32m1_m(meq, vcnt_acc, 1, vl);

            vint32m1_t vdst_eq = __riscv_vadd_vv_i32m1(vdst, va, vl);
            vdst = __riscv_vmerge_vvm_i32m1(vdst, vdst_eq, meq, vl);

            vbool32_t mgt = __riscv_vmsgt_vx_i32m1_b32(va, t, vl);
            vint32m1_t vdiff = __riscv_vsub_vx_i32m1(va, t, vl);
            vint32m1_t vdst_gt = __riscv_vsub_vv_i32m1(vdst, vdiff, vl);
            vdst = __riscv_vmerge_vvm_i32m1(vdst, vdst_gt, mgt, vl);

            __riscv_vse32_v_i32m1(dst + i, vdst, vl);
            i += (int)vl;
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vsum_acc, vzero, vlmax);
        vint32m1_t vcnt = __riscv_vredsum_vs_i32m1_i32m1(vcnt_acc, vzero, vlmax);

        int reduce = 0;
        __riscv_vse32_v_i32m1(&reduce, vsum, (size_t)1);
        __riscv_vse32_v_i32m1(&updated, vcnt, (size_t)1);

        dst[start] += reduce;
    } else {
        const int *shift = a + 1;
        int len = (n - 1) - start;
        if (len > 0) {
            size_t vlmax = __riscv_vsetvl_e32m1((size_t)len);
            vint32m1_t vcnt_acc = __riscv_vmv_v_x_i32m1(0, vlmax);

            int i = start;
            while (i < n - 1) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)((n - 1) - i));
                vint32m1_t vshift = __riscv_vle32_v_i32m1(shift + i, vl);
                vint32m1_t vdst = __riscv_vle32_v_i32m1(dst + i, vl);

                vuint32m1_t vidx_u = __riscv_vid_v_u32m1(vl);
                vint32m1_t vidx = __riscv_vreinterpret_v_u32m1_i32m1(vidx_u);
                vidx = __riscv_vadd_vx_i32m1(vidx, i, vl);

                vint32m1_t vmix = __riscv_vadd_vv_i32m1(vshift, vidx, vl);
                vmix = __riscv_vadd_vx_i32m1(vmix, t, vl);

                vbool32_t mgt = __riscv_vmsgt_vv_i32m1_b32(vmix, vdst, vl);
                vcnt_acc = __riscv_vadd_vx_i32m1_m(mgt, vcnt_acc, 1, vl);

                vint32m1_t vodd = __riscv_vand_vx_i32m1(vmix, 1, vl);
                vint32m1_t vdec = __riscv_vsub_vv_i32m1(vdst, vodd, vl);
                vint32m1_t vout = __riscv_vmerge_vvm_i32m1(vdec, vmix, mgt, vl);

                __riscv_vse32_v_i32m1(dst + i, vout, vl);
                i += (int)vl;
            }

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
            vint32m1_t vcnt = __riscv_vredsum_vs_i32m1_i32m1(vcnt_acc, vzero, vlmax);
            __riscv_vse32_v_i32m1(&updated, vcnt, (size_t)1);
        }
    }

    return updated;
}

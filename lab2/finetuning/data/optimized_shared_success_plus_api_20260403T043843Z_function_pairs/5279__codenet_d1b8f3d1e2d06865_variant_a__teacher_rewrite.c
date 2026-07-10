/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5279
 * Dataset record id: teacher::codenet_d1b8f3d1e2d06865_variant_a::grounded_direct_v1
 * sample_id: codenet_d1b8f3d1e2d06865_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int count_symmetric_runs_strided(const int *data, int n, int stride, int tolerance)
{
    if (data == 0 || n <= 0 || stride <= 0 || tolerance < 0) {
        return 0;
    }

    int count = 0;
    for (int c = 0; c < n; ++c) {
        int l = c;
        int r = c;
        while (l >= 0 && r < n) {
            int diff = data[l * stride] - data[r * stride];
            if (diff < 0) diff = -diff;
            if (diff > tolerance) {
                break;
            }
            count += 1;
            --l;
            ++r;
        }

        l = c;
        r = c + 1;
        while (l >= 0 && r < n) {
            int diff = data[l * stride] - data[r * stride];
            if (diff < 0) diff = -diff;
            if (diff > tolerance) {
                break;
            }
            count += 1;
            --l;
            ++r;
        }
    }

    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_symmetric_runs_strided(const int *data, int n, int stride, int tolerance)
{
    if (data == 0 || n <= 0 || stride <= 0 || tolerance < 0) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    ptrdiff_t neg_byte_stride = -byte_stride;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int c = 0; c < n; ++c) {
        int l = c;
        int r = c;
        while (l >= 0 && r < n) {
            int remaining_left = l + 1;
            int remaining_right = n - r;
            int remaining = remaining_left < remaining_right ? remaining_left : remaining_right;
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

            vint32m1_t vleft = __riscv_vlse32_v_i32m1(data + l * stride, neg_byte_stride, vl);
            vint32m1_t vright = __riscv_vlse32_v_i32m1(data + r * stride, byte_stride, vl);
            vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vleft, vright, vl);
            vint32m1_t vneg = __riscv_vrsub_vx_i32m1(vdiff, 0, vl);
            vint32m1_t vabs = __riscv_vmax_vv_i32m1(vdiff, vneg, vl);

            vbool32_t mfail = __riscv_vmsgt_vx_i32m1_b32(vabs, tolerance, vl);
            long first_fail = __riscv_vfirst_m_b32(mfail, vl);
            size_t matched = (first_fail < 0) ? vl : (size_t)first_fail;

            if (matched > 0) {
                vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                vbool32_t mprefix = __riscv_vmsltu_vx_u32m1_b32(vid, (unsigned int)matched, vl);
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
                vint32m1_t vincr = __riscv_vmerge_vvm_i32m1(vzero, vone, mprefix, vl);
                vcnt = __riscv_vadd_vv_i32m1(vcnt, vincr, vl);
            }

            l -= (int)matched;
            r += (int)matched;
            if (matched < vl) {
                break;
            }
        }

        l = c;
        r = c + 1;
        while (l >= 0 && r < n) {
            int remaining_left = l + 1;
            int remaining_right = n - r;
            int remaining = remaining_left < remaining_right ? remaining_left : remaining_right;
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

            vint32m1_t vleft = __riscv_vlse32_v_i32m1(data + l * stride, neg_byte_stride, vl);
            vint32m1_t vright = __riscv_vlse32_v_i32m1(data + r * stride, byte_stride, vl);
            vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vleft, vright, vl);
            vint32m1_t vneg = __riscv_vrsub_vx_i32m1(vdiff, 0, vl);
            vint32m1_t vabs = __riscv_vmax_vv_i32m1(vdiff, vneg, vl);

            vbool32_t mfail = __riscv_vmsgt_vx_i32m1_b32(vabs, tolerance, vl);
            long first_fail = __riscv_vfirst_m_b32(mfail, vl);
            size_t matched = (first_fail < 0) ? vl : (size_t)first_fail;

            if (matched > 0) {
                vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                vbool32_t mprefix = __riscv_vmsltu_vx_u32m1_b32(vid, (unsigned int)matched, vl);
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
                vint32m1_t vincr = __riscv_vmerge_vvm_i32m1(vzero, vone, mprefix, vl);
                vcnt = __riscv_vadd_vv_i32m1(vcnt, vincr, vl);
            }

            l -= (int)matched;
            r += (int)matched;
            if (matched < vl) {
                break;
            }
        }
    }

    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vcnt, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}

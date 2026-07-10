/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2957
 * Dataset record id: teacher::codenet_6d1df26657f5c046_variant_a::grounded_direct_v1
 * sample_id: codenet_6d1df26657f5c046_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int compress_and_reduce_strided(const int *src, int n, int stride, int threshold, int *dst) {
    if (src == 0 || dst == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int out_n = 0;
    int running = 0;
    for (int i = 0; i < n; i += stride) {
        int x = *(src + i);
        if (x > threshold) {
            running += x - threshold;
        } else {
            running -= (threshold - x) / 2;
        }
        *(dst + out_n) = running;
        out_n++;
    }

    int total = 0;
    for (int i = out_n - 1; i >= 0; --i) {
        int v = dst[i];
        if (i + 1 < out_n && v < dst[i + 1]) {
            v = (v + dst[i + 1]) / 2;
        }
        dst[i] = v;
        total += v;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compress_and_reduce_strided(const int *src, int n, int stride, int threshold, int *dst)
{
    if (src == 0 || dst == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int out_n = (n + stride - 1) / stride;
    int running = 0;
    int produced = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    while (produced < out_n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(out_n - produced));
        const vint32m1_t vx = __riscv_vlse32_v_i32m1(src + (ptrdiff_t)produced * (ptrdiff_t)stride, byte_stride, vl);
        const vbool32_t mgt = __riscv_vmsgt_vx_i32m1_b32(vx, threshold, vl);

        const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        const vint32m1_t vdelta_gt = __riscv_vsub_vx_i32m1(vx, threshold, vl);

        const vint32m1_t vdiff = __riscv_vrsub_vx_i32m1(vx, threshold, vl);
        const vint32m1_t vhalf = __riscv_vsra_vx_i32m1(vdiff, 1, vl);
        const vint32m1_t vdelta_le = __riscv_vsub_vv_i32m1(vzero, vhalf, vl);

        const vint32m1_t vdelta = __riscv_vmerge_vvm_i32m1(vdelta_le, vdelta_gt, mgt, vl);

        vint32m1_t scan = vdelta;
        for (size_t offset = 1; offset < vl; offset <<= 1) {
            const vint32m1_t shifted = __riscv_vslideup_vx_i32m1(vzero, scan, offset, vl);
            scan = __riscv_vadd_vv_i32m1(scan, shifted, vl);
        }

        const vint32m1_t vout = __riscv_vadd_vx_i32m1(scan, running, vl);
        __riscv_vse32_v_i32m1(dst + produced, vout, vl);
        running = __riscv_vmv_x_s_i32m1_i32(__riscv_vslidedown_vx_i32m1(vout, vl - 1, vl));
        produced += (int)vl;
    }

    int total = 0;
    for (int i = out_n - 1; i >= 0; --i) {
        int v = dst[i];
        if (i + 1 < out_n && v < dst[i + 1]) {
            v = (v + dst[i + 1]) / 2;
        }
        dst[i] = v;
        total += v;
    }

    return total;
}

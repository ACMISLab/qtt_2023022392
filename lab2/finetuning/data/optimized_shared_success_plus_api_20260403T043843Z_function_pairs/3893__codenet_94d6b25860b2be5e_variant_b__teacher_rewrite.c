/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3893
 * Dataset record id: teacher::codenet_94d6b25860b2be5e_variant_b::grounded_direct_v1
 * sample_id: codenet_94d6b25860b2be5e_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int reduce_block_neighbors(const int *src, int rows, int cols, int src_stride, int *dst, int dst_stride) {
    int r = 0;
    int checksum = 0;

    while (r + 1 < rows) {
        int c = 0;
        while (c + 1 < cols) {
            int base = r * src_stride + c;
            long long diag0 = (long long)src[base] + (long long)src[base + src_stride + 1];
            long long diag1 = (long long)src[base + 1] + (long long)src[base + src_stride];

            if (diag0 <= 0) diag0 = 1 - diag0;
            if (diag1 <= 0) diag1 = 1 - diag1;

            while (diag0 > 0 && diag1 > 0) {
                if (diag0 > diag1) {
                    diag0 %= diag1;
                } else {
                    diag1 %= diag0;
                }
            }

            long long g = diag0 + diag1;
            long long avg4 = (long long)src[base]
                           + (long long)src[base + 1]
                           + (long long)src[base + src_stride]
                           + (long long)src[base + src_stride + 1];

            long long cell = g + avg4 / 4;
            if (cell > 2147483647LL) cell = 2147483647LL;
            if (cell < -2147483648LL) cell = -2147483648LL;

            dst[(r / 2) * dst_stride + (c / 2)] = (int)cell;
            checksum += (int)g;

            c += 2;
        }
        r += 2;
    }

    return checksum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_block_neighbors(const int *src, int rows, int cols, int src_stride, int *dst, int dst_stride) {
    const ptrdiff_t stride_bytes = (ptrdiff_t)2 * (ptrdiff_t)sizeof(int32_t);

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    const vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint64m2_t vzero64 = __riscv_vmv_v_x_i64m2(0, vlmax);

    vint32m1_t vacc = vzero32;
    const int blocks = cols >> 1;

    for (int r = 0; r + 1 < rows; r += 2) {
        const int32_t *row0 = (const int32_t *)(src + (ptrdiff_t)r * (ptrdiff_t)src_stride);
        const int32_t *row1 = row0 + src_stride;
        int32_t *out = (int32_t *)(dst + (ptrdiff_t)(r >> 1) * (ptrdiff_t)dst_stride);

        for (int b = 0; b < blocks; b += (int)vlmax) {
            const size_t rem = (size_t)(blocks - b);
            const size_t chunk = (rem < vlmax) ? rem : vlmax;
            const vbool32_t mactive = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)chunk, vlmax);

            const ptrdiff_t col0 = (ptrdiff_t)b * (ptrdiff_t)2;
            const int32_t *p0e = row0 + col0;
            const int32_t *p0o = p0e + 1;
            const int32_t *p1e = row1 + col0;
            const int32_t *p1o = p1e + 1;

            vint32m1_t va = __riscv_vlse32_v_i32m1_m(mactive, p0e, stride_bytes, vlmax);
            vint32m1_t vb = __riscv_vlse32_v_i32m1_m(mactive, p0o, stride_bytes, vlmax);
            vint32m1_t vc = __riscv_vlse32_v_i32m1_m(mactive, p1e, stride_bytes, vlmax);
            vint32m1_t vd = __riscv_vlse32_v_i32m1_m(mactive, p1o, stride_bytes, vlmax);

            va = __riscv_vmerge_vvm_i32m1(vzero32, va, mactive, vlmax);
            vb = __riscv_vmerge_vvm_i32m1(vzero32, vb, mactive, vlmax);
            vc = __riscv_vmerge_vvm_i32m1(vzero32, vc, mactive, vlmax);
            vd = __riscv_vmerge_vvm_i32m1(vzero32, vd, mactive, vlmax);

            vint64m2_t vdiag0 = __riscv_vwadd_vv_i64m2(va, vd, vlmax);
            vint64m2_t vdiag1 = __riscv_vwadd_vv_i64m2(vb, vc, vlmax);

            const vbool32_t md0_le0 = __riscv_vmand_mm_b32(mactive, __riscv_vmsle_vx_i64m2_b32(vdiag0, 0, vlmax), vlmax);
            const vbool32_t md1_le0 = __riscv_vmand_mm_b32(mactive, __riscv_vmsle_vx_i64m2_b32(vdiag1, 0, vlmax), vlmax);

            const vint64m2_t vdiag0_fix = __riscv_vrsub_vx_i64m2(vdiag0, 1LL, vlmax);
            const vint64m2_t vdiag1_fix = __riscv_vrsub_vx_i64m2(vdiag1, 1LL, vlmax);
            vdiag0 = __riscv_vmerge_vvm_i64m2(vdiag0, vdiag0_fix, md0_le0, vlmax);
            vdiag1 = __riscv_vmerge_vvm_i64m2(vdiag1, vdiag1_fix, md1_le0, vlmax);
            vdiag0 = __riscv_vmerge_vvm_i64m2(vzero64, vdiag0, mactive, vlmax);
            vdiag1 = __riscv_vmerge_vvm_i64m2(vzero64, vdiag1, mactive, vlmax);

            vint64m2_t vx = vdiag0;
            vint64m2_t vy = vdiag1;
            vbool32_t my = __riscv_vmand_mm_b32(mactive, __riscv_vmsne_vx_i64m2_b32(vy, 0, vlmax), vlmax);
            while (__riscv_vcpop_m_b32(my, vlmax) != 0) {
                const vint64m2_t rrem = __riscv_vrem_vv_i64m2_m(my, vx, vy, vlmax);
                vx = __riscv_vmerge_vvm_i64m2(vx, vy, my, vlmax);
                vy = __riscv_vmerge_vvm_i64m2(vy, rrem, my, vlmax);
                my = __riscv_vmand_mm_b32(mactive, __riscv_vmsne_vx_i64m2_b32(vy, 0, vlmax), vlmax);
            }

            const vint64m2_t vg = vx;
            const vint64m2_t v01 = __riscv_vwadd_vv_i64m2(va, vb, vlmax);
            const vint64m2_t v23 = __riscv_vwadd_vv_i64m2(vc, vd, vlmax);
            const vint64m2_t vavg4 = __riscv_vadd_vv_i64m2(v01, v23, vlmax);

            const vint64m2_t vavg_div4 = __riscv_vdiv_vx_i64m2(vavg4, 4, vlmax);
            const vint64m2_t vcell = __riscv_vadd_vv_i64m2(vg, vavg_div4, vlmax);
            const vint32m1_t vcell32 = __riscv_vnclip_wx_i32m1(vcell, 0, 0, vlmax);

            __riscv_vse32_v_i32m1_m(mactive, out + b, vcell32, vlmax);

            vint32m1_t vg32 = __riscv_vnclip_wx_i32m1(vg, 0, 0, vlmax);
            vg32 = __riscv_vmerge_vvm_i32m1(vzero32, vg32, mactive, vlmax);
            vacc = __riscv_vadd_vv_i32m1(vacc, vg32, vlmax);
        }
    }

    const vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero32, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}

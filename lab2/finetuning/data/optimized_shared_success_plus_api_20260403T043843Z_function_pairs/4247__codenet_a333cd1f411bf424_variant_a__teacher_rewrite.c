/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4247
 * Dataset record id: teacher::codenet_a333cd1f411bf424_variant_a::grounded_direct_v1
 * sample_id: codenet_a333cd1f411bf424_variant_a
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
long long reduce_strided_falling(const int *values, const int *orders, int len, int stride)
{
    if (values == 0 || orders == 0 || len <= 0 || stride <= 0) {
        return 0;
    }

    long long total = 0;
    for (int i = 0; i < len; i += stride) {
        int n = *(values + i);
        int r = *(orders + i);

        if (n <= 0 || r <= 0) {
            continue;
        }
        if (r > n) {
            r = n;
        }

        long long prod = 1;
        for (int k = 0; k < r; ++k) {
            prod *= (long long)(n - k);
        }

        if (((i / stride) & 1) == 0) {
            total += prod;
        } else {
            total -= prod;
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long reduce_strided_falling(const int *values, const int *orders, int len, int stride)
{
    if (values == 0 || orders == 0 || len <= 0 || stride <= 0) {
        return 0;
    }

    int trip_count = (len + stride - 1) / stride;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e64m2((size_t)trip_count);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    int t = 0;
    while (t < trip_count) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(trip_count - t));

        const int *vbase = values + (long)t * (long)stride;
        const int *obase = orders + (long)t * (long)stride;

        int rmax = 0;
        for (size_t j = 0; j < vl; ++j) {
            int n = vbase[(long)j * (long)stride];
            int r = obase[(long)j * (long)stride];
            if (n > 0 && r > 0) {
                if (r > n) {
                    r = n;
                }
                if (r > rmax) {
                    rmax = r;
                }
            }
        }

        vint32m1_t vn = __riscv_vlse32_v_i32m1(vbase, byte_stride, vl);
        vint32m1_t vr = __riscv_vlse32_v_i32m1(obase, byte_stride, vl);

        vbool32_t mn = __riscv_vmsgt_vx_i32m1_b32(vn, 0, vl);
        vbool32_t mr = __riscv_vmsgt_vx_i32m1_b32(vr, 0, vl);
        vbool32_t mvalid = __riscv_vmand_mm_b32(mn, mr, vl);
        vint32m1_t r_clamp = __riscv_vmin_vv_i32m1(vr, vn, vl);

        vint64m2_t vprod = __riscv_vmv_v_x_i64m2(1, vl);
        vint64m2_t vone64 = __riscv_vmv_v_x_i64m2(1, vl);

        for (int k = 0; k < rmax; ++k) {
            vbool32_t mactive = __riscv_vmsgt_vx_i32m1_b32(r_clamp, k, vl);
            vint32m1_t f32 = __riscv_vsub_vx_i32m1(vn, k, vl);
            vint64m2_t f64 = __riscv_vsext_vf2_i64m2(f32, vl);
            vint64m2_t fsel = __riscv_vmerge_vvm_i64m2(vone64, f64, mactive, vl);
            vprod = __riscv_vmul_vv_i64m2(vprod, fsel, vl);
        }

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vtrip = __riscv_vadd_vx_u32m1(vid, (unsigned)t, vl);
        vuint32m1_t vbit = __riscv_vand_vx_u32m1(vtrip, 1u, vl);
        vbool32_t modd = __riscv_vmsne_vx_u32m1_b32(vbit, 0u, vl);

        vint64m2_t vneg = __riscv_vneg_v_i64m2(vprod, vl);
        vprod = __riscv_vmerge_vvm_i64m2(vprod, vneg, modd, vl);

        vint64m2_t vzero64 = __riscv_vmv_v_x_i64m2(0, vl);
        vprod = __riscv_vmerge_vvm_i64m2(vzero64, vprod, mvalid, vl);
        vacc = __riscv_vadd_vv_i64m2(vacc, vprod, vl);

        t += (int)vl;
    }

    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vlmax);
    int64_t reduced[1];
    __riscv_vse64_v_i64m1(reduced, vsum, 1);
    return (long long)reduced[0];
}
